"""
train_baselines.py
==================
Train and evaluate the four traditional ML baselines on handcrafted lexical
URL features:

  * Logistic Regression
  * Random Forest
  * SVM  (RBF SVC with probability estimates)
  * XGBoost

For each model we report accuracy, precision, recall, F1, ROC-AUC, false
positive rate and mean single-URL inference latency, plus 5-fold cross-
validated accuracy. Models + the fitted StandardScaler + the feature column
order are persisted to models/ so the API can load them.

Outputs
-------
models/scaler.joblib
models/feature_columns.json
models/logreg.joblib, models/rf.joblib, models/svm.joblib, models/xgb.joblib
models/baselines_manifest.json     (best baseline name, etc.)
results/baselines_metrics.csv
results/roc_baselines.png
results/baselines_bars.png
"""

from __future__ import annotations

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# allow "python src/train_baselines.py" from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_NAMES, features_to_vector  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_CSV = os.path.join(ROOT, "data", "urls.csv")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
SEED = 1337

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_xy():
    df = pd.read_csv(DATA_CSV)
    X = np.array([features_to_vector(u) for u in df["url"].tolist()], dtype=float)
    y = df["label"].to_numpy(dtype=int)
    return X, y, df["url"].tolist()


def mean_latency_ms(model, X_scaled, n=500):
    """Mean wall-clock latency to score a single URL's feature vector."""
    n = min(n, len(X_scaled))
    samples = X_scaled[:n]
    t0 = time.perf_counter()
    for i in range(n):
        model.predict_proba(samples[i : i + 1])
    return (time.perf_counter() - t0) / n * 1000.0


def build_models():
    return {
        "logreg": LogisticRegression(max_iter=2000, random_state=SEED),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=None, n_jobs=-1, random_state=SEED
        ),
        "svm": SVC(kernel="rbf", C=2.0, gamma="scale", probability=True,
                   random_state=SEED),
        "xgb": XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.15,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=SEED, n_jobs=-1, tree_method="hist",
        ),
    }


FILENAMES = {"logreg": "logreg.joblib", "rf": "rf.joblib",
             "svm": "svm.joblib", "xgb": "xgb.joblib"}
PRETTY = {"logreg": "LogisticRegression", "rf": "RandomForest",
          "svm": "SVM (RBF)", "xgb": "XGBoost"}


def main():
    print("Loading dataset and extracting features ...")
    X, y, _urls = load_xy()
    print(f"  {X.shape[0]} URLs, {X.shape[1]} features each")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()
    rows = []
    roc_data = {}

    for key, model in models.items():
        name = PRETTY[key]
        print(f"\nTraining {name} ...")
        # cross-validated accuracy on the training split
        cv_acc = cross_val_score(model, X_tr_s, y_tr, cv=cv, scoring="accuracy")
        model.fit(X_tr_s, y_tr)

        proba = model.predict_proba(X_te_s)[:, 1]
        pred = (proba >= 0.5).astype(int)

        acc = accuracy_score(y_te, pred)
        prec = precision_score(y_te, pred, zero_division=0)
        rec = recall_score(y_te, pred, zero_division=0)
        f1 = f1_score(y_te, pred, zero_division=0)
        auc = roc_auc_score(y_te, proba)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        lat = mean_latency_ms(model, X_te_s)

        rows.append({
            "model": name,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "false_positive_rate": round(fpr, 4),
            "cv_accuracy_mean": round(cv_acc.mean(), 4),
            "cv_accuracy_std": round(cv_acc.std(), 4),
            "latency_ms_per_url": round(lat, 4),
        })
        fpr_curve, tpr_curve, _ = roc_curve(y_te, proba)
        roc_data[name] = (fpr_curve, tpr_curve, auc)

        joblib.dump(model, os.path.join(MODELS_DIR, FILENAMES[key]))
        print(f"  acc={acc:.4f} f1={f1:.4f} auc={auc:.4f} "
              f"cv={cv_acc.mean():.4f} lat={lat:.4f} ms/url")

    metrics_df = pd.DataFrame(rows)
    metrics_csv = os.path.join(RESULTS_DIR, "baselines_metrics.csv")
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"\nWrote {metrics_csv}")

    # best baseline by F1 (tie-broken by AUC)
    best_idx = metrics_df.sort_values(["f1", "roc_auc"], ascending=False).index[0]
    best_pretty = metrics_df.loc[best_idx, "model"]
    best_key = {v: k for k, v in PRETTY.items()}[best_pretty]
    with open(os.path.join(MODELS_DIR, "baselines_manifest.json"), "w") as f:
        json.dump({
            "best_baseline_key": best_key,
            "best_baseline_name": best_pretty,
            "files": FILENAMES,
            "pretty": PRETTY,
        }, f, indent=2)
    print(f"Best baseline: {best_pretty}  ->  models/{FILENAMES[best_key]}")

    # ---- ROC plot ----
    plt.figure(figsize=(7, 6))
    for name, (fp_c, tp_c, auc) in roc_data.items():
        plt.plot(fp_c, tp_c, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Traditional ML Baselines")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_baselines.png"), dpi=120)
    plt.close()

    # ---- metrics bar chart ----
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics_df))
    width = 0.15
    plt.figure(figsize=(10, 6))
    for i, col in enumerate(metric_cols):
        plt.bar(x + i * width, metrics_df[col], width, label=col)
    plt.xticks(x + width * 2, metrics_df["model"], rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Baseline Model Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "baselines_bars.png"), dpi=120)
    plt.close()

    print("\nMetrics table:")
    print(metrics_df.to_string(index=False))
    print("\nSaved plots: results/roc_baselines.png, results/baselines_bars.png")


if __name__ == "__main__":
    main()
