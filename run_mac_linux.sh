#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -f ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment..."
  python3 -m venv .venv
  echo "[2/3] Installing dependencies..."
  ./.venv/bin/pip install -r requirements.txt
fi

echo "[3/3] Starting MedScreen AI (make sure LM Studio Local Server is running on http://localhost:1234/v1)..."
./.venv/bin/streamlit run app.py
