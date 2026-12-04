#!/bin/bash
# Start the CivicLens citizen app: http://localhost:8502  (stop with Ctrl+C)
# Uses the local ./data (reports.db, uploads) and ./models (the checkpoint named in config.yaml).
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/streamlit run app/streamlit_app.py --server.port 8502
