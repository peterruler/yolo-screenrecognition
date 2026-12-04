#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "Run bash scripts/install.sh first." >&2
  exit 1
fi
export YOLO_CONFIG_DIR="$PWD/.yolo"
exec .venv/bin/python app.py "$@"
