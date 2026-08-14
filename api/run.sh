#!/usr/bin/env bash
# Start the phishing-URL inference API.
# Usage: bash api/run.sh   [PORT]
set -euo pipefail

# repo root = parent of this script's directory
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${1:-8000}"

# prefer the project venv if present
if [ -x ".venv/bin/uvicorn" ]; then
  UVICORN=".venv/bin/uvicorn"
elif [ -x ".venv/bin/python" ]; then
  UVICORN=".venv/bin/python -m uvicorn"
else
  UVICORN="uvicorn"
fi

echo "Starting API on http://127.0.0.1:${PORT}  (docs at /docs)"
exec $UVICORN api.main:app --host 127.0.0.1 --port "${PORT}"
