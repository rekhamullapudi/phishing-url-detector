"""
features.py
===========
Two representations of a raw URL string:

1. `extract_features(url)` -> handcrafted lexical feature dict, used by the
   traditional ML baselines (LogReg, RandomForest, SVM, XGBoost). No network,
   no WHOIS -- purely lexical so it works offline and at browser speed.

2. `char_encode(url, maxlen)` -> padded integer sequence over a fixed
   character vocabulary, used by the char-level LSTM.

Keeping both here means the API and training scripts share one source of truth
for feature order / vocabulary.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Handcrafted lexical features
# ---------------------------------------------------------------------------

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "bank", "paypal",
    "webscr", "signin", "confirm", "password", "billing", "wallet", "recover",
    "unlock", "suspended", "alert", "security", "authenticate", "invoice",
    "payment", "ebayisapi", "cmd",
]

SPECIAL_CHARS = ".-_/?=&@%~+"

IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}(:\d+)?$")

# A stable, ordered list of common TLDs -> small integer code (label encoding).
# Anything else maps to 0 ("other"). Kept fixed so train/serve agree.
TLD_VOCAB = [
    "other", "com", "org", "net", "io", "edu", "gov", "co", "uk", "de", "fr",
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "buzz", "click", "link",
    "info", "biz", "online", "site", "live", "work", "loan", "zip", "mov",
    "review", "country", "science", "party", "cam", "ru", "cn", "br", "in",
]
_TLD_INDEX = {t: i for i, t in enumerate(TLD_VOCAB)}

# The canonical, ordered feature-name list. Training and inference both rely on
# this exact order.
FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "num_digits",
    "num_special",
    "num_dots",
    "num_subdomains",
    "has_ip",
    "has_at",
    "has_https",
    "num_suspicious_kw",
    "digit_ratio",
    "url_entropy",
    "has_punycode",
    "tld_code",
    "num_query_params",
    "num_hyphens",
    "host_digit_ratio",
    "is_shortener",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy", "t.ly",
}


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _split_host(url: str):
    """Return (scheme, host, path, query) tolerating scheme-less URLs."""
    u = url.strip()
    if "://" not in u:
        u = "http://" + u
    parsed = urlparse(u)
    host = parsed.hostname or ""
    return parsed.scheme, host, parsed.path or "", parsed.query or ""


def _tld_of(host: str) -> str:
    if not host or IP_RE.match(host):
        return "other"
    parts = host.split(".")
    return parts[-1].lower() if parts else "other"


def extract_features(url: str) -> dict:
    """Compute the handcrafted lexical feature dict for one URL."""
    url = str(url)
    scheme, host, path, query = _split_host(url)

    digits = sum(c.isdigit() for c in url)
    host_digits = sum(c.isdigit() for c in host)
    url_l = len(url)
    host_l = len(host)

    # host without port for IP / subdomain tests
    host_no_port = host.split(":")[0] if host else ""
    is_ip = 1 if IP_RE.match(host) else 0

    dots = host.count(".")
    # subdomains = labels beyond registrable domain (approx: dots - 1), IP -> 0
    num_sub = 0 if is_ip else max(0, dots - 1)

    kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url.lower())
    query_params = 0 if not query else len([p for p in query.split("&") if p])

    feats = {
        "url_length": url_l,
        "host_length": host_l,
        "path_length": len(path),
        "num_digits": digits,
        "num_special": sum(url.count(c) for c in SPECIAL_CHARS),
        "num_dots": url.count("."),
        "num_subdomains": num_sub,
        "has_ip": is_ip,
        "has_at": 1 if "@" in url else 0,
        "has_https": 1 if scheme == "https" else 0,
        "num_suspicious_kw": kw_count,
        "digit_ratio": digits / url_l if url_l else 0.0,
        "url_entropy": _shannon_entropy(url),
        "has_punycode": 1 if "xn--" in url.lower() else 0,
        "tld_code": _TLD_INDEX.get(_tld_of(host_no_port), 0),
        "num_query_params": query_params,
        "num_hyphens": url.count("-"),
        "host_digit_ratio": host_digits / host_l if host_l else 0.0,
        "is_shortener": 1 if host_no_port.lower() in SHORTENERS else 0,
    }
    return feats


def features_to_vector(url: str):
    """Return the feature values as a list in FEATURE_NAMES order."""
    f = extract_features(url)
    return [f[name] for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Character-level encoding for the LSTM
# ---------------------------------------------------------------------------

# Fixed vocabulary: index 0 = PAD, 1 = UNK, then the printable set we expect in
# URLs. Kept explicit so the saved model and the API always agree.
_URL_CHARS = (
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ":/?#[]@!$&'()*+,;=-._~%"
)
PAD_IDX = 0
UNK_IDX = 1
CHAR_TO_IDX = {ch: i + 2 for i, ch in enumerate(_URL_CHARS)}
VOCAB_SIZE = len(_URL_CHARS) + 2  # + PAD + UNK
DEFAULT_MAXLEN = 200


def char_encode(url: str, maxlen: int = DEFAULT_MAXLEN):
    """Lower-case, map chars to ids, truncate/pad to `maxlen`. Returns list[int]."""
    url = str(url).lower()[:maxlen]
    seq = [CHAR_TO_IDX.get(ch, UNK_IDX) for ch in url]
    if len(seq) < maxlen:
        seq = seq + [PAD_IDX] * (maxlen - len(seq))
    return seq


def get_vocab_config(maxlen: int = DEFAULT_MAXLEN) -> dict:
    """Serialisable config so train_lstm can persist the exact vocab used."""
    return {
        "chars": _URL_CHARS,
        "pad_idx": PAD_IDX,
        "unk_idx": UNK_IDX,
        "vocab_size": VOCAB_SIZE,
        "maxlen": maxlen,
    }


if __name__ == "__main__":
    demo = "https://paypal.com@payp4l-secure-login.top/verify?id=deadbeef"
    print("URL:", demo)
    for k, v in extract_features(demo).items():
        print(f"  {k:18s} {v}")
    print("char_encode[:20]:", char_encode(demo, 40)[:20])
    print("vocab size:", VOCAB_SIZE)
