"""
make_dataset.py
================
Generate a realistic, *synthetic-but-plausible* labelled dataset of URLs for
the phishing-detection research artefact.

Why synthetic by default?
-------------------------
This project must run fully offline (no network downloads). We therefore
GENERATE ~6000 balanced URLs (phishing vs legitimate) using rule-based
generators that reproduce the lexical signatures documented in the phishing
literature:

  * legitimate  -> well-known-style registrable domains, https, short paths,
                   common TLDs, few/no digits, no IP hosts.
  * phishing    -> IP-literal hosts, long hostnames, many subdomains,
                   suspicious keywords (login/verify/secure/account/update/
                   bank/paypal/webscr), '@' symbols, excessive hyphens,
                   punycode / look-alike domains, hex tokens, unusual TLDs,
                   URL shorteners, long query strings.

Determinism
-----------
We use numpy's Generator (np.random.default_rng(SEED)) and pass the seed
explicitly. We deliberately avoid Python's `random` and `datetime` because the
execution environment may restrict them. Running this script twice yields the
identical urls.csv.

Using REAL data instead
-----------------------
See `load_real_dataset()` at the bottom. If you drop real feeds into data/raw/
(PhishTank CSV for phishing, Tranco/Alexa top-list for legitimate) you can build
a real dataset with the same output schema. Synthetic remains the default so the
pipeline runs with zero network access.

Output
------
data/urls.csv  with columns:  url,label     (label: 1 = phishing, 0 = legit)
"""

from __future__ import annotations

import os
import numpy as np

SEED = 1337
N_PER_CLASS = 3000          # ~6000 total, balanced
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "urls.csv")

# ---------------------------------------------------------------------------
# Vocabulary pools (kept as literals so no external files are needed)
# ---------------------------------------------------------------------------

LEGIT_BRANDS = [
    "google", "wikipedia", "github", "stackoverflow", "amazon", "microsoft",
    "apple", "netflix", "reddit", "nytimes", "bbc", "cnn", "linkedin",
    "spotify", "dropbox", "airbnb", "coursera", "medium", "wordpress",
    "mozilla", "python", "docker", "kaggle", "adobe", "cloudflare", "shopify",
    "twitch", "pinterest", "quora", "yelp", "zoom", "slack", "notion",
    "atlassian", "gitlab", "digitalocean", "heroku", "vercel", "npmjs",
    "stripe", "paypal", "chase", "wellsfargo", "citibank", "hsbc", "fedex",
    "ups", "dhl", "walmart", "target", "ebay", "etsy", "bestbuy", "costco",
]

LEGIT_TLDS = ["com", "org", "net", "io", "edu", "gov", "co", "co.uk", "de", "fr"]

LEGIT_PATH_WORDS = [
    "", "about", "home", "products", "help", "docs", "blog", "search",
    "news", "account", "pricing", "contact", "support", "download", "features",
    "learn", "watch", "explore", "signin", "settings",
]

# Suspicious keywords commonly seen in phishing URLs
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "bank", "paypal",
    "webscr", "signin", "confirm", "password", "billing", "wallet",
    "recover", "unlock", "suspended", "alert", "security", "authenticate",
    "validation", "invoice", "payment", "ebayisapi", "cmd", "dispatch",
]

# Look-alike / target brands abused in phishing
PHISH_TARGET_BRANDS = [
    "paypal", "apple", "microsoft", "amazon", "netflix", "google", "facebook",
    "instagram", "chase", "wellsfargo", "bankofamerica", "coinbase", "binance",
    "dhl", "fedex", "usps", "irs", "outlook", "office365", "icloud", "steam",
]

# Unusual / abused TLDs
PHISH_TLDS = [
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "buzz", "click", "link",
    "info", "biz", "online", "site", "live", "work", "loan", "zip", "mov",
    "review", "country", "kim", "science", "party", "rest", "cam",
]

URL_SHORTENERS = [
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy", "t.ly",
]

# Look-alike character substitutions for typosquatting
LOOKALIKE_SUBS = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}

HEX_CHARS = "0123456789abcdef"


# ---------------------------------------------------------------------------
# Small deterministic helpers built on top of a numpy Generator
# ---------------------------------------------------------------------------

def _choice(rng: np.random.Generator, seq):
    return seq[int(rng.integers(0, len(seq)))]


def _rand_token(rng: np.random.Generator, alphabet: str, lo: int, hi: int) -> str:
    n = int(rng.integers(lo, hi + 1))
    idx = rng.integers(0, len(alphabet), size=n)
    return "".join(alphabet[i] for i in idx)


def _maybe(rng: np.random.Generator, p: float) -> bool:
    return bool(rng.random() < p)


# ---------------------------------------------------------------------------
# Legitimate URL generator
# ---------------------------------------------------------------------------

def make_legit(rng: np.random.Generator) -> str:
    brand = _choice(rng, LEGIT_BRANDS)
    tld = _choice(rng, LEGIT_TLDS)

    host = f"{brand}.{tld}"
    # occasional benign subdomain
    if _maybe(rng, 0.30):
        sub = _choice(rng, ["www", "docs", "mail", "blog", "app", "api", "shop"])
        host = f"{sub}.{host}"

    # ~18% "hard" legit: real sites DO have long tracking/analytics URLs with
    # query strings, hyphens, digits and even the word 'account' or 'login'.
    # These deliberately overlap the phishing feature space so the task is not
    # trivially separable (mirrors real-world false-positive pressure).
    if _maybe(rng, 0.18):
        seg_words = ["account", "login", "signin", "products", "search",
                     "articles", "watch", "user", "profile", "settings"]
        segs = [_choice(rng, seg_words) for _ in range(int(rng.integers(2, 4)))]
        segs.append(_rand_token(rng, "abcdefghijklmnopqrstuvwxyz0123456789-", 8, 18))
        path = "/".join(segs)
        q = "&".join(f"{_choice(rng, ['utm_source', 'ref', 'sid', 'q', 'page', 'v'])}="
                     f"{_rand_token(rng, 'abcdefghijklmnopqrstuvwxyz0123456789', 4, 12)}"
                     for _ in range(int(rng.integers(1, 4))))
        return f"https://{host}/{path}?{q}"

    # short, clean path (0-2 segments)
    n_seg = int(rng.integers(0, 3))
    segs = [_choice(rng, LEGIT_PATH_WORDS) for _ in range(n_seg)]
    segs = [s for s in segs if s]
    path = "/".join(segs)

    url = f"https://{host}/{path}" if path else f"https://{host}/"

    # occasional short, clean query string
    if _maybe(rng, 0.15):
        key = _choice(rng, ["q", "id", "ref", "page", "lang"])
        val = _rand_token(rng, "abcdefghijklmnopqrstuvwxyz", 2, 6)
        url = f"{url}?{key}={val}"

    return url


# ---------------------------------------------------------------------------
# Phishing URL generator (mixes several archetypes)
# ---------------------------------------------------------------------------

def _lookalike(rng: np.random.Generator, brand: str) -> str:
    chars = list(brand)
    for i, c in enumerate(chars):
        if c in LOOKALIKE_SUBS and _maybe(rng, 0.5):
            chars[i] = LOOKALIKE_SUBS[c]
    out = "".join(chars)
    if out == brand and _maybe(rng, 0.5):  # force at least a hyphen variant
        out = brand + "-" + _choice(rng, ["secure", "login", "verify"])
    return out


def make_phish(rng: np.random.Generator) -> str:
    target = _choice(rng, PHISH_TARGET_BRANDS)
    kw = _choice(rng, SUSPICIOUS_KEYWORDS)
    scheme = "http" if _maybe(rng, 0.6) else "https"

    # ~15% "hard" phish: modern phishing increasingly uses https and a normal
    # .com so it looks clean -- only the brand-in-hostname / keyword gives it
    # away. Overlaps the legit space to keep the problem realistic.
    if _maybe(rng, 0.15):
        variant = f"{_lookalike(rng, target)}-{kw}"
        tld = _choice(rng, ["com", "net", "org", "co"])
        path_word = _choice(rng, SUSPICIOUS_KEYWORDS)
        return (f"https://{variant}.{tld}/{path_word}"
                f"?ref={_rand_token(rng, 'abcdefghijklmnopqrstuvwxyz', 4, 8)}")

    archetype = int(rng.integers(0, 6))

    if archetype == 0:
        # IP-literal host with suspicious path
        ip = ".".join(str(int(rng.integers(1, 255))) for _ in range(4))
        port = "" if _maybe(rng, 0.5) else f":{int(rng.integers(1024, 9999))}"
        path = f"{kw}/{target}/{_rand_token(rng, HEX_CHARS, 8, 24)}"
        url = f"{scheme}://{ip}{port}/{path}"

    elif archetype == 1:
        # brand as a subdomain of a junk domain + unusual TLD
        junk = _rand_token(rng, "abcdefghijklmnopqrstuvwxyz0123456789", 6, 14)
        tld = _choice(rng, PHISH_TLDS)
        host = f"{target}.{kw}.{junk}.{tld}"
        url = f"{scheme}://{host}/{kw}?session={_rand_token(rng, HEX_CHARS, 12, 32)}"

    elif archetype == 2:
        # '@' trick: real-looking left of @, attacker host on the right
        host = f"{_lookalike(rng, target)}-{kw}.{_choice(rng, PHISH_TLDS)}"
        url = (f"{scheme}://{target}.com@{host}/"
               f"{kw}/update?id={_rand_token(rng, HEX_CHARS, 8, 20)}")

    elif archetype == 3:
        # punycode / look-alike domain with hyphens
        host = f"xn--{_rand_token(rng, 'abcdefghijklmnopqrstuvwxyz', 6, 12)}-{kw}.{_choice(rng, PHISH_TLDS)}"
        many = "-".join([kw, target, "secure", "account"][: 1 + int(rng.integers(0, 4))])
        url = f"{scheme}://{many}.{host}/signin"

    elif archetype == 4:
        # URL shortener masking a phishing landing page
        sh = _choice(rng, URL_SHORTENERS)
        url = f"http://{sh}/{_rand_token(rng, 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', 5, 9)}"

    else:
        # deep sub-domain chain + long suspicious query string
        subs = ".".join(_rand_token(rng, "abcdefghijklmnopqrstuvwxyz", 3, 9)
                         for _ in range(int(rng.integers(3, 6))))
        host = f"{subs}.{_lookalike(rng, target)}.{_choice(rng, PHISH_TLDS)}"
        q = "&".join(f"{_choice(rng, SUSPICIOUS_KEYWORDS)}={_rand_token(rng, HEX_CHARS, 6, 16)}"
                     for _ in range(int(rng.integers(3, 7))))
        url = f"{scheme}://{host}/{kw}/{target}/index.php?{q}"

    return url


# ---------------------------------------------------------------------------
# Build + write
# ---------------------------------------------------------------------------

def build_synthetic(n_per_class: int = N_PER_CLASS, seed: int = SEED):
    """Return (urls, labels) lists; deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    rows = []
    seen = set()

    def _add(gen, label):
        # generate uniques so duplicates don't inflate the set
        attempts = 0
        while attempts < n_per_class * 20 and sum(1 for r in rows if r[1] == label) < n_per_class:
            u = gen(rng)
            attempts += 1
            if u in seen:
                continue
            seen.add(u)
            rows.append((u, label))

    _add(make_legit, 0)
    _add(make_phish, 1)

    # ~1.5% label noise: real crowd-sourced feeds (PhishTank) contain mislabels
    # and stale entries. A little noise prevents a perfect 1.0 score and makes
    # the model comparison meaningful.
    noise_frac = 0.015
    n_flip = int(len(rows) * noise_frac)
    flip_idx = rng.choice(len(rows), size=n_flip, replace=False)
    for i in flip_idx:
        u, y = rows[i]
        rows[i] = (u, 1 - y)

    # shuffle deterministically
    order = rng.permutation(len(rows))
    urls = [rows[i][0] for i in order]
    labels = [rows[i][1] for i in order]
    return urls, labels


def write_csv(urls, labels, path: str = OUT_CSV):
    # write manually to avoid any pandas quoting surprises with URLs
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "label"])
        for u, y in zip(urls, labels):
            w.writerow([u, y])


# ---------------------------------------------------------------------------
# OPTIONAL: build from REAL feeds if the user supplies them
# ---------------------------------------------------------------------------

def load_real_dataset(
    phishtank_csv: str = None,
    legit_list: str = None,
    max_per_class: int = 3000,
):
    """
    Build a REAL dataset instead of the synthetic one.

    Parameters
    ----------
    phishtank_csv : path to a PhishTank export CSV (must contain a 'url' column).
                    Download: https://phishtank.org/developer_info.php
    legit_list    : path to a legitimate top-domains list. Either the Tranco
                    CSV (rank,domain) or a plain text file with one domain/URL
                    per line. Tranco: https://tranco-list.eu/  (Alexa also works)

    Returns (urls, labels). Legitimate bare domains are prefixed with https://.
    Use this only when you have downloaded the feeds; the default pipeline uses
    the fully-offline synthetic generator above.
    """
    import pandas as pd

    urls, labels = [], []

    ph = pd.read_csv(phishtank_csv)
    ph_urls = ph["url"].dropna().astype(str).tolist()[:max_per_class]
    urls += ph_urls
    labels += [1] * len(ph_urls)

    leg_lines = []
    with open(legit_list, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Tranco format "rank,domain"
            if "," in line and line.split(",")[0].isdigit():
                line = line.split(",", 1)[1]
            if not line.startswith("http"):
                line = "https://" + line
            leg_lines.append(line)
    leg_lines = leg_lines[:max_per_class]
    urls += leg_lines
    labels += [0] * len(leg_lines)

    return urls, labels


def main():
    urls, labels = build_synthetic()
    write_csv(urls, labels)
    n = len(urls)
    n_phish = sum(labels)
    print(f"Wrote {n} URLs to {OUT_CSV}")
    print(f"  phishing (label=1): {n_phish}")
    print(f"  legit    (label=0): {n - n_phish}")
    print("Sample legit :", next(u for u, y in zip(urls, labels) if y == 0))
    print("Sample phish :", next(u for u, y in zip(urls, labels) if y == 1))


if __name__ == "__main__":
    main()
