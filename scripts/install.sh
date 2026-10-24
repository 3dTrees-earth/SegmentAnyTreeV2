#!/usr/bin/env bash
# Install SegmentAnyTreeV2 into the active Python 3.10 environment (venv or conda).
#
# Requirements: an NVIDIA GPU driver for CUDA 12.x, and the CUDA 12.1 toolkit (nvcc) to compile pointops.
# Usage (from the repository root):   bash scripts/install.sh
# Optional:  SATV2_SKIP_FLASH=1  skip flash-attn (then inference runs with --no-flash, see README)
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'PY'
import sys
assert sys.version_info[:2] == (3, 10), f"Python 3.10 expected, found {sys.version.split()[0]}"
PY
command -v nvcc >/dev/null || { echo "nvcc not found: load or install the CUDA 12.1 toolkit first (needed for pointops)" >&2; exit 1; }

python -m pip install --upgrade pip wheel setuptools
# 1. PyTorch 2.5.1 built for CUDA 12.1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# 2. scatter / cluster operations (prebuilt wheels for this exact PyTorch + CUDA)
python -m pip install torch_scatter==2.1.2 torch_cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
# 3. sparse convolution (used by the backbone's sparse-conv positional encoding)
python -m pip install spconv-cu121==2.3.8
# 4. pure-Python requirements
python -m pip install -r requirements.txt
# 5. flash attention: the prebuilt wheel for PyTorch 2.5 / CUDA 12 / Python 3.10 (building from source takes hours)
FLASH_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
if [[ "${SATV2_SKIP_FLASH:-0}" != 1 ]]; then
  python -m pip install "$FLASH_WHEEL" || python -m pip install flash-attn==2.8.3 --no-build-isolation
fi
# 6. pointops CUDA extension (compiled here; set TORCH_CUDA_ARCH_LIST, e.g. "8.0;8.6;9.0", to target other GPUs)
python -m pip install ./libs/pointops --no-build-isolation
python -m segmentanytreev2.check_install
