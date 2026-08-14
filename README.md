# Detecting Phishing URLs Using Deep Learning: A Browser Extension Prototype

A self-contained university research artefact that compares a **deep-learning
model (char-level LSTM)** against **four traditional ML baselines**
(Logistic Regression, Random Forest, SVM, XGBoost) for phishing-URL detection,
and ships a **real-time Manifest V3 browser extension** backed by a small
**FastAPI** inference service.

Everything runs **fully offline on a CPU**. No datasets are downloaded — a
realistic, rule-based **synthetic dataset** is generated locally (with clear
instructions to swap in real PhishTank / Tranco data if you have it).

---

## Six research stages (proposal mapping)

The artefact follows the six stages set out in the proposal:

1. **Literature review.** Phishing-URL detection is well studied. Prior work
   consistently finds phishing URLs carry *lexical* tells the user rarely
   inspects: IP-literal hosts, `@`-tricks, deep sub-domain chains, brand
   look-alikes / typosquatting, punycode (`xn--`), suspicious keywords
   (`login`/`verify`/`secure`/`paypal`), unusual/abused TLDs, URL shorteners and
   long random query strings (Ma et al., *Beyond Blacklists*, 2009; Sahingoz et
   al., *Machine-learning-based phishing detection from URLs*, 2019; Le et al.,
   *URLNet*, 2018). Two modelling families dominate: (a) **handcrafted lexical
   features + traditional ML** (Logistic Regression, Random Forest, SVM,
   XGBoost) and (b) **deep character/sequence models** (char-CNN/LSTM) that learn
   directly from the raw URL string. This project reproduces both and compares
   them head-to-head — exactly the gap the proposal targets. These documented
   signatures directly drive both the feature set (`src/features.py`) and the
   synthetic generator (`data/make_dataset.py`).
2. **Data collection** — `data/make_dataset.py` (synthetic by default; real
   PhishTank + Tranco/Alexa loader via `load_real_dataset()`, see below).
3. **Feature extraction** — `src/features.py` (19 lexical features + char-level
   encoding for the LSTM).
4. **Model development** — `src/train_baselines.py` (4 ML baselines) and
   `src/train_lstm.py` (char-LSTM).
5. **Model evaluation** — metrics + plots in `results/` (accuracy, precision,
   recall, F1, ROC-AUC, false-positive rate, k-fold CV, inference latency).
6. **Integration with the extension** — `api/main.py` (FastAPI inference) +
   `extension/` (MV3 browser extension that warns in real time).

---

## Architecture

```
                         ┌──────────────────────────────────────────────┐
                         │                 OFFLINE TRAINING              │
                         │                                              │
  data/make_dataset.py ─▶│  data/urls.csv  (6,000 balanced URLs)        │
                         │        │                                     │
                         │        ├─ src/features.py ── lexical feats ─▶ src/train_baselines.py
                         │        │                        (19 feats)     │   │  LogReg / RF / SVM / XGB
                         │        │                                     │   ▼
                         │        └─ src/features.py ── char_encode ───▶ src/train_lstm.py
                         │                                (char seq)     │   │  PyTorch Char-LSTM
                         │                                              │   ▼
                         │                              models/*.joblib, models/lstm.pt
                         │                              results/*.csv, results/*.png
                         └──────────────────────────────────────────────┘
                                             │
                                             ▼  (models loaded lazily)
   ┌──────────────┐     POST /predict     ┌───────────────────────────┐
   │  MV3 browser  │  ───────────────────▶ │  FastAPI  (api/main.py)    │
   │  extension    │                       │  GET  /health              │
   │               │  ◀─────────────────── │  POST /predict             │
   │ background.js │   {phishing, prob,    │  POST /predict_batch       │
   │ content.js    │    model, latency}    │  src/predict.py (inference)│
   │ popup.html/js │                       └───────────────────────────┘
   └──────────────┘                                    ▲
        │ badge + warning banner                       │
        ▼                                     models/ + src/features.py
   flagged tab gets a red "!" badge
   and an injected top warning banner
```

---

## Quick start

```bash
cd phishing-url-detector

# 1. Create the virtual environment (Python 3.10) and install deps (CPU-only)
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
#   macOS + XGBoost only: XGBoost needs the OpenMP runtime.
#   If you see "libomp.dylib could not be loaded", run:  brew install libomp

# 2. Generate the (synthetic, deterministic) dataset  ->  data/urls.csv
python data/make_dataset.py

# 3. Train the four ML baselines  ->  models/*.joblib, results/baselines_*
python src/train_baselines.py

# 4. Train the char-level LSTM  ->  models/lstm.pt, results/all_metrics.csv
python src/train_lstm.py

# 5. Start the inference API (http://127.0.0.1:8000, docs at /docs)
bash api/run.sh
#   or:  uvicorn api.main:app --port 8000

# 6. Load the browser extension (Chrome/Edge/Brave):
#    chrome://extensions  ->  enable "Developer mode"
#    ->  "Load unpacked"  ->  select the  extension/  folder
#    Then browse; the toolbar badge shows the risk score and flagged
#    pages get a red warning banner. Click the icon for the popup.
```

Test the models without the browser at all:

```bash
python src/predict.py                       # scores a few demo URLs
open extension/demo.html                    # type/paste a URL, calls the API
curl -s -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"url":"http://192.168.4.11/secure/paypal/login","model":"lstm"}'
```

---

## The models

| Component            | Input representation                     | Library      |
|---------------------|------------------------------------------|--------------|
| Logistic Regression | 19 handcrafted lexical features (scaled) | scikit-learn |
| Random Forest       | same                                     | scikit-learn |
| SVM (RBF)           | same                                     | scikit-learn |
| XGBoost             | same                                     | xgboost      |
| **Char-LSTM (DL)**  | raw URL as a char-index sequence         | PyTorch      |

**Handcrafted features** (`src/features.py`): URL / host / path length, digit
count & ratio, special-char count, dot / sub-domain count, IP-literal host,
`@` presence, HTTPS, suspicious-keyword count, Shannon entropy, punycode
(`xn--`) flag, label-encoded TLD, query-param count, hyphen count, host digit
ratio, URL-shortener flag.

**LSTM** (`src/train_lstm.py`): `Embedding(32) → LSTM(64) → masked mean-pool →
Linear → sigmoid`. Masked mean-pooling over real (non-pad) timesteps is what
makes it converge quickly on CPU — pooling avoids the trailing-PAD problem that
stalls a naive "last hidden state" readout. Trains ~10 epochs in well under a
minute.

### Evaluation metrics

Each model reports **accuracy, precision, recall, F1, ROC-AUC, false-positive
rate**, 5-fold **cross-validated accuracy** (baselines), and **mean single-URL
inference latency**. Every model uses the same stratified 80/20 **train/test
split**; the baselines additionally run **5-fold stratified cross-validation**
(`StratifiedKFold`) on the training split, reported as `cv_accuracy_mean ±
cv_accuracy_std`. The LSTM is evaluated on the held-out test split only (no CV) —
its CV cells in `all_metrics.csv` are intentionally blank. See `results/`:

- `results/baselines_metrics.csv` — the four baselines
- `results/all_metrics.csv` — LSTM + baselines side by side
- `results/roc_baselines.png` — ROC curves
- `results/baselines_bars.png`, `results/model_comparison.png` — bar charts

> These are produced by an actual training run on the synthetic data. On this
> deliberately-separable-but-noisy dataset all models land around **0.98–0.99**
> accuracy / AUC; the LSTM matches the baselines while learning purely from raw
> characters. The lexical baselines are also **10–100× faster per URL**, which
> matters for a real-time extension — a useful finding in itself.

---

## Data: synthetic by default, real if you have it

**Why synthetic?** The artefact must run with **zero network access**.
`data/make_dataset.py` deterministically generates ~6,000 balanced URLs
(`numpy.random.default_rng(1337)`; Python's `random`/`datetime` are avoided in
case the environment restricts them) that reproduce documented phishing
signatures:

- **Legitimate**: well-known-style domains, HTTPS, short clean paths, common
  TLDs — plus a slice of "hard" legit URLs (long tracking paths, query strings,
  the words *login*/*account*) so the task is not trivially separable.
- **Phishing**: IP-literal hosts, deep sub-domain chains, suspicious keywords
  (`login`, `verify`, `secure`, `account`, `paypal`, `webscr`, …), `@` tricks,
  hyphen/look-alike domains, punycode (`xn--`), hex tokens, unusual TLDs, URL
  shorteners, long query strings — plus a slice of "clean-looking" phish
  (HTTPS + `.com`). ~1.5 % label noise is injected to mimic real crowd-sourced
  feeds.

**Using real data instead.** `data/make_dataset.py` includes
`load_real_dataset(phishtank_csv, legit_list)`:

1. Download a **PhishTank** export CSV (must contain a `url` column) —
   <https://phishtank.org/developer_info.php>
2. Download a legitimate top-domains list — **Tranco** (`rank,domain`) at
   <https://tranco-list.eu/> (Alexa top-1M also works), or a plain text file of
   one domain/URL per line.
3. Call `load_real_dataset("path/to/phishtank.csv", "path/to/tranco.csv")`,
   write the returned `(urls, labels)` to `data/urls.csv` with `write_csv`, then
   re-run the training scripts unchanged (same schema `url,label`).

---

## API reference (`api/main.py`)

| Method & path        | Body                                   | Returns |
|----------------------|----------------------------------------|---------|
| `GET  /health`       | —                                      | status + which model artefacts exist |
| `POST /predict`      | `{"url": "...", "model": "auto"}`      | `{url, phishing, probability, model, latency_ms}` |
| `POST /predict_batch`| `{"urls": [...], "model": "rf"}`       | `{model, results: [...]}` |

`model` ∈ `auto` (best baseline from the training manifest) `| logreg | rf |
svm | xgb | lstm`. **CORS is fully open** so the extension can call the local
API from any origin. Models load **lazily** and are cached; if you hit the API
before training, `/health` reports `models_trained: false` with a clear
"train first" message.

---

## Browser extension (`extension/`, Manifest V3)

| File            | Role |
|-----------------|------|
| `manifest.json` | MV3 manifest; permissions `tabs`, `activeTab`, `webNavigation`, `storage`, `scripting`; host access to the local API only. |
| `background.js` | Service worker. Classifies the URL at the **earliest** MV3 signal — `webNavigation.onBeforeNavigate`, which fires *before* the page is entered — POSTing it to `/predict` and setting a green/red **badge** with the risk score before the page paints. Re-runs at `onCommitted` (DOM now exists) to inject the warning banner via the content script. Caches the latest verdict per tab. MV3 service workers cannot *block* a navigation synchronously (that needs `declarativeNetRequest`), so the extension warns as early as feasible rather than hard-blocking. |
| `content.js`    | Injects a fixed **red warning banner** at the top of a flagged page. |
| `warning.css`   | Banner styles (high z-index + `!important`, with inline fallbacks). |
| `popup.html/js` | Popup showing the active tab's **risk gauge**, a **model selector**, threshold, and a **configurable API URL** (persisted in `chrome.storage.local`). Works standalone too. |
| `demo.html`     | Test harness — type any URL and see the verdict without browsing. |

### Security / proposal risk notes (DOM & selectors)

- **URL-only classification.** The extension classifies the *URL string* only;
  it never reads page content for the model. This limits exposure to hostile
  page scripts.
- **DOM injection is isolated.** `content.js` is the only component that touches
  the page DOM. It *prepends* a single node with a unique id
  (`#pud-warning-banner`) and never reads/edits existing page elements. Content
  scripts run in an isolated world, so the API verdict is never exposed to the
  page's JS.
- **Hostile-CSS resilience.** Because arbitrary sites control their own CSS, the
  banner could be visually overridden; we defend with a max `z-index`,
  `!important` rules, and inline critical styles as a fallback.
- **Least host access.** `host_permissions` is scoped to the local API
  (`127.0.0.1:8000` / `localhost:8000`) rather than all hosts.

---

## Repository layout

```
phishing-url-detector/
├── data/make_dataset.py        # synthetic generator (+ real-data loader)
├── data/urls.csv               # generated (gitignored)
├── src/features.py             # lexical features + char_encode
├── src/train_baselines.py      # LogReg / RF / SVM / XGBoost
├── src/train_lstm.py           # PyTorch char-LSTM
├── src/predict.py              # unified inference (used by CLI + API)
├── api/main.py                 # FastAPI service
├── api/run.sh                  # start script
├── extension/                  # MV3 extension (background/content/popup/demo)
├── models/                     # trained artefacts (gitignored)
├── results/                    # metrics CSVs (kept) + plots (gitignored)
├── requirements.txt
└── README.md
```

## Reproducibility & limitations

- Fixed seed **1337** throughout → deterministic dataset and splits.
- Results reflect **synthetic** data; absolute numbers will differ on real
  PhishTank/Tranco feeds — the pipeline and comparison methodology transfer
  directly. Swap the data (above) to obtain real-world numbers.
- Features are **lexical only** (no WHOIS/DNS/network) so everything runs
  offline and at browser speed.
