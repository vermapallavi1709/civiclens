#!/bin/bash
# Start the CivicLens label review page.
# master.csv and reviews.csv are read from / written to Google Drive (Drive for desktop);
# images are read from the fast local copy in ./data (same filenames as on Drive).
#
# Usage (from anywhere):  bash ~/Desktop/"Capstone Project"/scripts/review.sh
# Then open http://localhost:8501 in your browser. Stop with Ctrl+C.
set -e
cd "$(dirname "$0")/.."
DRIVE_DATA=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/civiclens/data 2>/dev/null | head -1)
if [ -z "$DRIVE_DATA" ]; then
  echo "Google Drive folder 'My Drive/civiclens/data' not found. Is Google Drive for desktop running?"
  exit 1
fi
echo "Labels: $DRIVE_DATA"
echo "Images: $PWD/data"
CIVICLENS_DATA_ROOT="$DRIVE_DATA" CIVICLENS_REVIEW_IMAGES_ROOT="$PWD/data" \
  exec .venv/bin/streamlit run src/civiclens/labelling/review_app.py --server.port 8501
