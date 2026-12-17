#!/usr/bin/env bash
# Create .venv, install PyTorch with CUDA and the remaining requirements.
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
  echo "uv: $(uv --version)"
  uv venv .venv --python 3.12 || uv venv .venv
  VPY=.venv/bin/python
  uv pip install --python "$VPY" torch --index-url https://download.pytorch.org/whl/cu126 \
    || uv pip install --python "$VPY" torch --index-url https://download.pytorch.org/whl/cu124 \
    || uv pip install --python "$VPY" torch
  uv pip install --python "$VPY" -r requirements.txt
else
  PY=${PYTHON:-python3}
  "$PY" -m venv .venv
  VPY=.venv/bin/python
  "$VPY" -m pip install --upgrade pip wheel
  "$VPY" -m pip install torch --index-url https://download.pytorch.org/whl/cu126 \
    || "$VPY" -m pip install torch
  "$VPY" -m pip install -r requirements.txt
fi

"$VPY" - <<'PY'
import sys
import torch

print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| available:", torch.cuda.is_available())
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"gpu: {gpu.name}, {gpu.total_memory / 1e9:.1f} GB")
PY

echo
echo "Готово. Дальше: source .venv/bin/activate"
