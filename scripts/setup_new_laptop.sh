#!/bin/bash
# Set up CivicLens on a new Mac, after `git clone` and with Google Drive for desktop signed in.
# Usage (from the repo folder):  bash scripts/setup_new_laptop.sh
#
# 1. Creates .venv and installs the pinned packages.
# 2. Copies from Google Drive "My Drive/civiclens" to the local folders the scripts read:
#    data/images (≈1–2 GB), the app's model checkpoint into models/, reports.db and uploads.
#    master.csv, reviews.csv and model_prelabels.csv stay on Drive (the scripts read them there).
# 3. Creates .streamlit/secrets.toml from the example if missing (you paste your own key in it).
# Safe to run again: existing files are not overwritten.
set -e
cd "$(dirname "$0")/.."
G=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/civiclens 2>/dev/null | head -1)
if [ -z "$G" ]; then
  echo "Google Drive folder 'My Drive/civiclens' not found. Install Google Drive for desktop,"
  echo "sign in with the account that has the civiclens folder, wait for it to appear, then rerun."
  exit 1
fi
PY=$(command -v python3.15 || command -v python3)
echo "Python: $PY ($($PY --version))"

if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pip install -q -e .

mkdir -p data/images data/uploads models
echo "Copying images from Drive (first time takes a while)…"
rsync -a --ignore-existing "$G/data/images/" data/images/
rsync -a --ignore-existing "$G/data/uploads/" data/uploads/ 2>/dev/null || true
[ -f data/reports.db ] || cp "$G/data/reports.db" data/reports.db 2>/dev/null || true
CKPT=$(.venv/bin/python -c "import yaml;print(yaml.safe_load(open('configs/config.yaml'))['inference']['checkpoint'])")
[ -f "models/$CKPT" ] || cp "$G/models/$CKPT" "models/$CKPT"

if [ ! -f .streamlit/secrets.toml ]; then
  cp .streamlit/secrets.toml.example .streamlit/secrets.toml
  echo "Created .streamlit/secrets.toml: open it and paste your OpenRouter key (never commit it)."
fi
echo "Done: $(ls data/images | wc -l | tr -d ' ') images, model $CKPT."
echo "Next: bash scripts/review.sh   (label review page)   or   bash scripts/app.sh   (citizen app)"
