"""
api/main.py
===========
FastAPI inference service for the phishing-URL detector.

Endpoints
---------
GET  /health                     -> service + model-artefact status
POST /predict        {url, model?}          -> single URL verdict
POST /predict_batch  {urls[], model?}       -> batch verdicts

`model` is optional and one of: auto | logreg | rf | svm | xgb | lstm.
CORS is fully open so the MV3 browser extension (which runs on arbitrary
origins) can call the local API. Models are loaded lazily on first use and
cached; if the models have not been trained yet the API returns a clear
"train first" message instead of a 500.

Run:  bash api/run.sh     (or: uvicorn api.main:app --port 8000)
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# make src/ importable whether launched from repo root or api/
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import predict as P  # noqa: E402

app = FastAPI(
    title="Phishing URL Detector API",
    version="1.0.0",
    description="LSTM vs traditional-ML phishing URL classifier (research artefact).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

VALID_MODELS = ["auto", "logreg", "rf", "svm", "xgb", "lstm"]


class PredictRequest(BaseModel):
    url: str = Field(..., description="The URL to classify")
    model: Optional[str] = Field("auto", description="auto|logreg|rf|svm|xgb|lstm")


class BatchRequest(BaseModel):
    urls: List[str]
    model: Optional[str] = Field("auto")


@app.get("/health")
def health():
    status = P.available_models()
    trained = status.get("scaler", False) and any(
        status.get(k, False) for k in ["logreg", "rf", "svm", "xgb"]
    )
    return {
        "status": "ok",
        "models_trained": trained,
        "artefacts": status,
        "best_baseline": P.best_baseline_key() if trained else None,
        "valid_models": VALID_MODELS,
        "message": (
            "Ready." if trained else
            "Models not trained yet. Run: python src/train_baselines.py && "
            "python src/train_lstm.py"
        ),
    }


def _score(url: str, model: str):
    try:
        r = P.predict_url(url, model=model)
        return {
            "url": r["url"],
            "phishing": bool(r["label"]),
            "probability": r["prob"],
            "model": r["model"],
            "latency_ms": r["latency_ms"],
        }
    except (RuntimeError, ValueError) as e:
        return {"url": url, "error": str(e)}


@app.post("/predict")
def predict(req: PredictRequest):
    model = (req.model or "auto").lower()
    if model not in VALID_MODELS:
        return {"error": f"Invalid model '{req.model}'. Choose from {VALID_MODELS}."}
    return _score(req.url, model)


@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    model = (req.model or "auto").lower()
    if model not in VALID_MODELS:
        return {"error": f"Invalid model '{req.model}'. Choose from {VALID_MODELS}."}
    return {"model": model, "results": [_score(u, model) for u in req.urls]}


@app.get("/")
def root():
    return {"service": "phishing-url-detector", "docs": "/docs", "health": "/health"}
