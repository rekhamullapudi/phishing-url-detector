"""
train_lstm.py
=============
Char-level LSTM phishing classifier in PyTorch (CPU-friendly).

Architecture:  Embedding -> LSTM -> last hidden state -> Linear -> sigmoid.

The model reads the raw URL as a sequence of characters (no handcrafted
features), so it can in principle learn signatures the lexical baselines miss.
We keep it small (embed=32, hidden=64, 1 layer) so a few epochs converge in
well under a minute on CPU.

Outputs
-------
models/lstm.pt            (state_dict)
models/lstm_config.json   (vocab + hyper-params so the API rebuilds the net)
results/lstm_metrics.csv
results/all_metrics.csv        (LSTM + 4 baselines, same metric columns)
results/model_comparison.png   (grouped bar chart across all 5 models)
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import char_encode, get_vocab_config, VOCAB_SIZE, DEFAULT_MAXLEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_CSV = os.path.join(ROOT, "data", "urls.csv")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
SEED = 1337

# Most URLs are well under 120 chars; a shorter window means fewer PAD steps
# diluting the sequence signal and faster CPU training.
MAXLEN = 120
EMBED_DIM = 32
HIDDEN = 64
EPOCHS = 10
BATCH = 128
LR = 2e-3
PAD_IDX = 0

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)


class CharLSTM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 hidden=HIDDEN, pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        # mask out PAD positions so pooling ignores padding
        mask = (x != self.embed.padding_idx).float()   # (B, L)
        emb = self.embed(x)                             # (B, L, E)
        out, _ = self.lstm(emb)                         # (B, L, H)
        # masked mean-pool over real timesteps (robust to variable URL length)
        summed = (out * mask.unsqueeze(-1)).sum(dim=1)  # (B, H)
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = summed / lengths                       # (B, H)
        h = self.dropout(pooled)
        return self.fc(h).squeeze(1)                    # (B,) logits


def load_encoded():
    df = pd.read_csv(DATA_CSV)
    X = np.array([char_encode(u, MAXLEN) for u in df["url"].tolist()],
                 dtype=np.int64)
    y = df["label"].to_numpy(dtype=np.float32)
    return X, y


def evaluate(model, X_te_t, y_te):
    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        proba = torch.sigmoid(logits).numpy()
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_te, pred)
    prec = precision_score(y_te, pred, zero_division=0)
    rec = recall_score(y_te, pred, zero_division=0)
    f1 = f1_score(y_te, pred, zero_division=0)
    auc = roc_auc_score(y_te, proba)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return acc, prec, rec, f1, auc, fpr, proba


def single_url_latency_ms(model, sample_urls, n=500):
    """Latency of encode + forward for one URL (what the API actually does)."""
    model.eval()
    n = min(n, len(sample_urls))
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            enc = torch.tensor([char_encode(sample_urls[i], MAXLEN)],
                               dtype=torch.long)
            torch.sigmoid(model(enc))
    return (time.perf_counter() - t0) / n * 1000.0


def main():
    print("Loading + char-encoding dataset ...")
    X, y = load_encoded()
    df = pd.read_csv(DATA_CSV)
    urls = df["url"].tolist()

    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y,
                                      random_state=SEED)
    X_tr = torch.tensor(X[tr_idx], dtype=torch.long)
    y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)
    X_te_t = torch.tensor(X[te_idx], dtype=torch.long)
    y_te = y[te_idx]
    te_urls = [urls[i] for i in te_idx]

    model = CharLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH,
                        shuffle=True)

    print(f"Training CharLSTM ({EPOCHS} epochs, CPU) ...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        acc, *_ = evaluate(model, X_te_t, y_te)
        print(f"  epoch {ep}/{EPOCHS}  train_loss={total/len(X_tr):.4f}  "
              f"test_acc={acc:.4f}")

    acc, prec, rec, f1, auc, fpr, _ = evaluate(model, X_te_t, y_te)
    lat = single_url_latency_ms(model, te_urls)
    print(f"\nLSTM  acc={acc:.4f} f1={f1:.4f} auc={auc:.4f} "
          f"fpr={fpr:.4f} lat={lat:.4f} ms/url")

    # ---- persist model + config ----
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "lstm.pt"))
    cfg = get_vocab_config(MAXLEN)
    cfg.update({"embed_dim": EMBED_DIM, "hidden": HIDDEN,
                "vocab_size": VOCAB_SIZE, "pad_idx": 0})
    with open(os.path.join(MODELS_DIR, "lstm_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    lstm_row = {
        "model": "CharLSTM (DL)",
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "false_positive_rate": round(fpr, 4),
        "latency_ms_per_url": round(lat, 4),
    }
    pd.DataFrame([lstm_row]).to_csv(
        os.path.join(RESULTS_DIR, "lstm_metrics.csv"), index=False)

    # ---- combine with baselines ----
    # Keep the cross-validation columns (baselines only) so the combined table
    # documents that k-fold CV was performed. The LSTM has no CV (single
    # held-out split), so its CV cells are left blank -- see README.
    base_csv = os.path.join(RESULTS_DIR, "baselines_metrics.csv")
    common = ["model", "accuracy", "precision", "recall", "f1", "roc_auc",
              "false_positive_rate", "cv_accuracy_mean", "cv_accuracy_std",
              "latency_ms_per_url"]
    if os.path.exists(base_csv):
        base = pd.read_csv(base_csv).reindex(columns=common)
        lstm_df = pd.DataFrame([lstm_row]).reindex(columns=common)
        allm = pd.concat([base, lstm_df], ignore_index=True)
    else:
        print("WARNING: baselines_metrics.csv not found -- run train_baselines "
              "first for the full comparison. Writing LSTM-only table.")
        allm = pd.DataFrame([lstm_row]).reindex(columns=common)

    all_csv = os.path.join(RESULTS_DIR, "all_metrics.csv")
    allm.to_csv(all_csv, index=False)
    print(f"\nWrote {all_csv}")
    print(allm.to_string(index=False))

    # ---- comparison bar chart ----
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(allm))
    width = 0.15
    plt.figure(figsize=(11, 6))
    for i, col in enumerate(metric_cols):
        plt.bar(x + i * width, allm[col], width, label=col)
    plt.xticks(x + width * 2, allm["model"], rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Comparison - LSTM (DL) vs Traditional ML Baselines")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=120)
    plt.close()
    print("Saved results/model_comparison.png")


if __name__ == "__main__":
    main()
