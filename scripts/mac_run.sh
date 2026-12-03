#!/bin/bash
# Run a Python script on the Mac with the same data layout as Colab:
# labels/splits from Google Drive, images from the local ./data copy,
# checkpoints and reports read from / written to Drive.
# Usage: bash scripts/mac_run.sh scripts/<script>.py [args...]
set -e
cd "$(dirname "$0")/.."
G=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/civiclens 2>/dev/null | head -1)
if [ -z "$G" ]; then
  echo "Google Drive folder 'My Drive/civiclens' not found. Is Google Drive for desktop running?"
  exit 1
fi
SCRIPT="$1"; shift
CIVICLENS_DATA_ROOT="$G/data" CIVICLENS_MODELS_ROOT="$G/models" CIVICLENS_REPORTS_ROOT="$G/reports" \
CIVICLENS_REVIEW_IMAGES_ROOT="$PWD/data" PYTORCH_ENABLE_MPS_FALLBACK=1 \
  exec .venv/bin/python "$SCRIPT" "$@"
