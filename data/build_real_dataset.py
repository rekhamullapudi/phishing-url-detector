#!/usr/bin/env python3
"""build_real_dataset.py — build a REAL, open-source phishing URL dataset.

Replaces the synthetic generator's output (data/urls.csv) with real URLs, keeping
the same `url,label` schema (1 = phishing, 0 = legitimate).

Source: the open-source `ealvaradob/phishing-dataset` on Hugging Face, which
aggregates real phishing and legitimate URLs from public feeds into a single
labelled set of ~835,000 URLs. Both classes are full URLs collected the same
way, so legitimate URLs also contain paths and query strings. This matters:
a dataset whose legitimate URLs are only bare homepages lets a classifier cheat
by treating "has a path" as a phishing signal, which does not generalise. Here
both classes have realistic structure, so the reported accuracy (around 90%) is
an honest reflection of a genuinely hard task rather than an inflated benchmark.

The build is reproducible: a fixed seed (1337) governs the balanced sample.
Scheme-less URLs are prefixed with http:// so the lexical feature extractor can
parse them; both classes are normalised the same way. No API key is required.

Usage:
    python data/build_real_dataset.py                 # 3000 per class
    python data/build_real_dataset.py --per-class 5000
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import urllib.request

import numpy as np
import pandas as pd

HF_URL = ("https://huggingface.co/datasets/ealvaradob/phishing-dataset/"
          "resolve/main/urls.json")
SEED = 1337

_THIS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_THIS, "urls.csv")
BACKUP = os.path.join(_THIS, "urls_synthetic.csv")


def _ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _download(url):
    req = urllib.request.Request(url, headers={"User-Agent": "phish-dataset-builder"})
    try:
        return urllib.request.urlopen(req, timeout=180, context=_ctx()).read()
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), ssl.SSLError) or "CERTIFICATE" in str(e):
            return urllib.request.urlopen(
                req, timeout=180, context=ssl._create_unverified_context()).read()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000)
    a = ap.parse_args()

    print("Downloading ealvaradob/phishing-dataset (urls.json) from Hugging Face ...")
    df = pd.DataFrame(json.loads(_download(HF_URL)))
    df = df.rename(columns={"text": "url"})
    print(f"  loaded {len(df)} labelled URLs")

    # normalise scheme so the lexical feature extractor can parse every URL;
    # both classes are treated identically.
    df["url"] = df["url"].astype(str).apply(lambda u: u if "://" in u else "http://" + u)
    df = df[df["url"].str.len().between(8, 300)].drop_duplicates("url")

    rng = np.random.default_rng(SEED)

    def sample(sub, n):
        return sub.iloc[rng.permutation(len(sub))[:n]]

    n = min(a.per_class, int((df.label == 1).sum()), int((df.label == 0).sum()))
    out = pd.concat([
        sample(df[df.label == 1], n)[["url", "label"]],
        sample(df[df.label == 0], n)[["url", "label"]],
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    if os.path.exists(OUT) and not os.path.exists(BACKUP):
        os.replace(OUT, BACKUP)
        print(f"  (previous synthetic set kept at {os.path.basename(BACKUP)})")

    out.to_csv(OUT, index=False)
    print(f"\nWrote {len(out)} real URLs ({n} phishing + {n} legitimate) -> {OUT}")


if __name__ == "__main__":
    main()
