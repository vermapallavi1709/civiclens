#!/bin/bash
# Train on the Mac: labels/splits from Google Drive, images from the local ./data copy,
# checkpoints and runs.csv written to Drive (same place as Colab).
# Usage: bash scripts/train_local.sh --note input320 --set model.input_size=320
set -e
cd "$(dirname "$0")/.."
G=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/civiclens 2>/dev/null | head -1)
if [ -z "$G" ]; then
  echo "Google Drive folder 'My Drive/civiclens' not found. Is Google Drive for desktop running?"
  exit 1
fi
CIVICLENS_DATA_ROOT="$G/data" CIVICLENS_MODELS_ROOT="$G/models" CIVICLENS_REPORTS_ROOT="$G/reports" \
CIVICLENS_REVIEW_IMAGES_ROOT="$PWD/data" PYTORCH_ENABLE_MPS_FALLBACK=1 \
  exec .venv/bin/python scripts/train_local.py "$@"
