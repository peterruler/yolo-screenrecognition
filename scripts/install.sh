#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Reuse the Spark's working, Blackwell-compatible PyTorch installation.
python3 -c 'import torch, torchvision, tkinter; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())'
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models logs
