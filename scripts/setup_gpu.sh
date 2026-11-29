#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
CS577_UV="${CS577_UV:-$HOME/.local/bin/uv}"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python"
if [ ! -x .venv/bin/python ]; then
  "$CS577_UV" venv --python 3.12 .venv
fi
"$CS577_UV" pip install --python .venv/bin/python -r requirements-gpu.txt --torch-backend=cu130
mkdir -p logs
