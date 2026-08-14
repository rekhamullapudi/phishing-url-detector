#!/usr/bin/env python3
"""Repeated-measures / paired significance for the model comparison.

Comparing classifiers on one dataset is a paired problem: every model is scored
on the same folds and the same held-out instances. Independent-samples tests are
therefore the wrong tool. This script reports two paired analyses:

  * FOLD-LEVEL: the four classical baselines share one StratifiedKFold split
    (identical folds), so their per-fold accuracies are matched blocks.
    -> Friedman omnibus + Wilcoxon signed-rank post-hoc (Holm-corrected).
  * INSTANCE-LEVEL: all five models (incl. the LSTM) are scored on the same
    held-out test set, so their per-URL correct/incorrect outcomes are paired.
    -> McNemar's exact test per pair (Holm-corrected) — the test Dietterich
       (1998) recommends for comparing two classifiers on one test set.

Runs offline from data/urls.csv and the trained models in models/.
Writes results/significance_repeated.csv.
"""
from __future__ import annotations
import itertools
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from features import features_to_vector, char_encode  # noqa: E402
import train_baselines as tb  # noqa: E402

DATA = os.path.join(ROOT, "data", "urls.csv")
MODELS = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "results", "significance_repeated.csv")
SEED = 1337


def holm(pairs):
    order = sorted(pairs, key=lambda kv: kv[1])
    m, out, prev = len(order), [], 0.0
    for i, (lab, p) in enumerate(order):
        adj = max(min(1.0, (m - i) * p), prev)
        prev = adj
        out.append((lab, p, adj))
    return out


def mcnemar_exact(a_correct, b_correct):
    a = np.asarray(a_correct, int); b = np.asarray(b_correct, int)
    b_only = int(((a == 1) & (b == 0)).sum())   # a right, b wrong
    c_only = int(((a == 0) & (b == 1)).sum())   # a wrong, b right
    n = b_only + c_only
    if n == 0:
        return b_only, c_only, 1.0
    p = min(1.0, 2 * stats.binom.cdf(min(b_only, c_only), n, 0.5))
    return b_only, c_only, p


def main():
    df = pd.read_csv(DATA)
    urls = df["url"].tolist()
    X = np.array([features_to_vector(u) for u in urls], dtype=float)
    y = df["label"].to_numpy(int)

    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_te = X[idx_tr], X[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]
    urls_te = [urls[i] for i in idx_te]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    rows = []

    # ---- FOLD-LEVEL: Friedman + Wilcoxon over the 4 baselines ---------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    keys = ["logreg", "rf", "svm", "xgb"]
    models = tb.build_models()
    per_fold = {k: [] for k in keys}
    for tr_i, te_i in cv.split(X_tr_s, y_tr):
        for k in keys:
            m = clone(models[k])
            m.fit(X_tr_s[tr_i], y_tr[tr_i])
            per_fold[k].append(float((m.predict(X_tr_s[te_i]) == y_tr[te_i]).mean()))
    fold_mat = [per_fold[k] for k in keys]
    chi, p = stats.friedmanchisquare(*fold_mat)
    rows.append({"level": "fold", "test": "friedman", "metric": "cv_accuracy",
                 "model_a": "4 baselines", "model_b": "-", "statistic": round(float(chi), 4),
                 "p_value": round(float(p), 6), "p_holm": "", "n_blocks": 5,
                 "note": "identical folds, matched blocks"})
    pf = []
    for ka, kb in itertools.combinations(keys, 2):
        try:
            stat, pp = stats.wilcoxon(per_fold[ka], per_fold[kb])
            pf.append((f"{tb.PRETTY[ka]}|{tb.PRETTY[kb]}", float(pp)))
        except ValueError:
            pf.append((f"{tb.PRETTY[ka]}|{tb.PRETTY[kb]}", 1.0))
    for lab, praw, adj in holm(pf):
        a, b = lab.split("|")
        rows.append({"level": "fold", "test": "wilcoxon", "metric": "cv_accuracy",
                     "model_a": a, "model_b": b, "statistic": "",
                     "p_value": round(praw, 6), "p_holm": round(adj, 6),
                     "n_blocks": 5, "note": "paired post-hoc (5 folds)"})

    # ---- INSTANCE-LEVEL: McNemar over all 5 models on the shared test set ---
    correct = {}
    for k in keys:
        mdl = joblib.load(os.path.join(MODELS, tb.FILENAMES[k]))
        pred = (mdl.predict_proba(X_te_s)[:, 1] >= 0.5).astype(int)
        correct[tb.PRETTY[k]] = (pred == y_te).astype(int)
    # LSTM
    try:
        import torch
        from predict import _get_lstm  # noqa
        model, cfg = _get_lstm()
        enc = torch.tensor([char_encode(u, cfg["maxlen"]) for u in urls_te], dtype=torch.long)
        with torch.no_grad():
            probs = torch.sigmoid(model(enc)).numpy()
        correct["CharLSTM (DL)"] = ((probs >= 0.5).astype(int) == y_te).astype(int)
    except Exception as e:  # torch/model missing -> skip LSTM gracefully
        print(f"  (LSTM skipped: {e})")

    names = list(correct.keys())
    print("Test-set accuracy:", {n: round(correct[n].mean(), 4) for n in names})
    pm = []
    for a, b in itertools.combinations(names, 2):
        bo, co, pp = mcnemar_exact(correct[a], correct[b])
        pm.append((f"{a}|{b}", pp, (bo, co)))
    cnt = {lab: c for lab, _, c in pm}
    for lab, praw, adj in holm([(l, p) for l, p, _ in pm]):
        a, b = lab.split("|")
        bo, co = cnt[lab]
        rows.append({"level": "instance", "test": "mcnemar_exact", "metric": "accuracy",
                     "model_a": a, "model_b": b, "statistic": f"a_only={bo},b_only={co}",
                     "p_value": round(praw, 6), "p_holm": round(adj, 6),
                     "n_blocks": len(y_te), "note": "paired on shared test set"})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 160, "display.max_columns", 20)
    print("\n" + out.to_string(index=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
