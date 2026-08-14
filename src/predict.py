"""
predict.py
==========
Unified inference layer used by both the CLI and the FastAPI service.

`predict_url(url, model="auto")` loads the requested model lazily (and caches
it), scores the URL, and returns:

    {"label": 0|1, "prob": float, "model": str, "latency_ms": float}

Supported `model` values:
    "auto"                        -> best baseline from the training manifest
    "logreg" | "rf" | "svm" | "xgb"  -> a specific baseline
    "lstm"                        -> the PyTorch char-level LSTM

Loading is graceful: if a model artefact is missing, a RuntimeError with a
clear "train first" message is raised (the API turns this into a friendly
response).
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
MODELS_DIR = os.path.join(_ROOT, "models")

import sys
sys.path.insert(0, _HERE)
from features import features_to_vector, char_encode, get_vocab_config  # noqa: E402

BASELINE_FILES = {
    "logreg": "logreg.joblib",
    "rf": "rf.joblib",
    "svm": "svm.joblib",
    "xgb": "xgb.joblib",
}
BASELINE_PRETTY = {
    "logreg": "LogisticRegression",
    "rf": "RandomForest",
    "svm": "SVM (RBF)",
    "xgb": "XGBoost",
}

# module-level caches so we load each artefact once
_scaler = None
_baseline_cache = {}
_lstm_model = None
_lstm_cfg = None


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _require(path: str, what: str):
    if not os.path.exists(path):
        raise RuntimeError(
            f"{what} not found at {path}. Train the models first: "
            f"run `python src/train_baselines.py` and `python src/train_lstm.py`."
        )


def _get_scaler():
    global _scaler
    if _scaler is None:
        p = os.path.join(MODELS_DIR, "scaler.joblib")
        _require(p, "Feature scaler")
        _scaler = joblib.load(p)
    return _scaler


def best_baseline_key() -> str:
    manifest = os.path.join(MODELS_DIR, "baselines_manifest.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            return json.load(f).get("best_baseline_key", "rf")
    return "rf"


def _get_baseline(key: str):
    if key not in _baseline_cache:
        fname = BASELINE_FILES[key]
        p = os.path.join(MODELS_DIR, fname)
        _require(p, f"Baseline model '{key}'")
        _baseline_cache[key] = joblib.load(p)
    return _baseline_cache[key]


def _get_lstm():
    """Import torch lazily so the baselines work even if torch is unavailable."""
    global _lstm_model, _lstm_cfg
    if _lstm_model is not None:
        return _lstm_model, _lstm_cfg

    import torch
    import torch.nn as nn

    cfg_path = os.path.join(MODELS_DIR, "lstm_config.json")
    pt_path = os.path.join(MODELS_DIR, "lstm.pt")
    _require(cfg_path, "LSTM config")
    _require(pt_path, "LSTM weights")

    with open(cfg_path) as f:
        cfg = json.load(f)

    class CharLSTM(nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden, pad_idx=0):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
            self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
            self.dropout = nn.Dropout(0.3)
            self.fc = nn.Linear(hidden, 1)

        def forward(self, x):
            mask = (x != self.embed.padding_idx).float()
            emb = self.embed(x)
            out, _ = self.lstm(emb)
            summed = (out * mask.unsqueeze(-1)).sum(dim=1)
            lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = summed / lengths
            return self.fc(self.dropout(pooled)).squeeze(1)

    model = CharLSTM(cfg["vocab_size"], cfg["embed_dim"], cfg["hidden"],
                     cfg.get("pad_idx", 0))
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()
    _lstm_model, _lstm_cfg = model, cfg
    return model, cfg


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _predict_baseline(url: str, key: str):
    model = _get_baseline(key)
    scaler = _get_scaler()
    vec = np.array([features_to_vector(url)], dtype=float)
    vec = scaler.transform(vec)
    t0 = time.perf_counter()
    prob = float(model.predict_proba(vec)[0, 1])
    latency = (time.perf_counter() - t0) * 1000.0
    return prob, latency, BASELINE_PRETTY[key]


def _predict_lstm(url: str):
    import torch
    model, cfg = _get_lstm()
    maxlen = cfg["maxlen"]
    t0 = time.perf_counter()
    enc = torch.tensor([char_encode(url, maxlen)], dtype=torch.long)
    with torch.no_grad():
        prob = float(torch.sigmoid(model(enc)).item())
    latency = (time.perf_counter() - t0) * 1000.0
    return prob, latency, "CharLSTM (DL)"


def predict_url(url: str, model: str = "auto", threshold: float = 0.5) -> dict:
    """Score one URL. `model` in {auto, logreg, rf, svm, xgb, lstm}."""
    key = model.lower().strip()
    if key in ("auto", "best", ""):
        key = best_baseline_key()

    if key == "lstm":
        prob, latency, name = _predict_lstm(url)
    elif key in BASELINE_FILES:
        prob, latency, name = _predict_baseline(url, key)
    else:
        raise ValueError(
            f"Unknown model '{model}'. Choose from: auto, "
            f"{', '.join(BASELINE_FILES)}, lstm."
        )

    return {
        "url": url,
        "label": int(prob >= threshold),
        "prob": round(prob, 4),
        "model": name,
        "latency_ms": round(latency, 3),
    }


def available_models() -> dict:
    """Report which artefacts are present (used by the API /health)."""
    status = {}
    for key, fname in BASELINE_FILES.items():
        status[key] = os.path.exists(os.path.join(MODELS_DIR, fname))
    status["lstm"] = os.path.exists(os.path.join(MODELS_DIR, "lstm.pt"))
    status["scaler"] = os.path.exists(os.path.join(MODELS_DIR, "scaler.joblib"))
    return status


if __name__ == "__main__":
    demos = [
        "https://www.github.com/features",
        "http://192.168.4.11:8080/secure/paypal/login/verify",
        "https://paypal.com@payp4l-secure-login.top/verify?id=deadbeef",
        "https://en.wikipedia.org/wiki/Phishing",
    ]
    for m in ["auto", "lstm"]:
        print(f"\n=== model={m} ===")
        for u in demos:
            r = predict_url(u, model=m)
            flag = "PHISH" if r["label"] else "legit"
            print(f"  [{flag}] p={r['prob']:.3f} {r['model']:18s} "
                  f"{r['latency_ms']:.2f}ms  {u}")
