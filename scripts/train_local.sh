#!/bin/bash
# Train on the Mac (Apple GPU). Usage: bash scripts/train_local.sh --note input320 --set model.input_size=320
exec bash "$(dirname "$0")/mac_run.sh" scripts/train_local.py "$@"
