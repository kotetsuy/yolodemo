#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv" PYTHONNOUSERSITE=1
unset PYTHONPATH
venv="$PWD/.venv-rocm102-py314"
if [[ ! -x "$venv/bin/python" ]]; then
  gpu_python=3.14
  if [[ -x "$PWD/.python/cpython-3.14.11-local/bin/python3" ]]; then
    gpu_python="$PWD/.python/cpython-3.14.11-local/bin/python3"
  fi
  uv venv --python "${PYTHON_FOR_ROCM102:-$gpu_python}" "$venv"
fi
uv pip install --python "$venv/bin/python" \
  --index https://stable.repo.amd.com/rocm/whl-next/ \
  --constraint scripts/migraphx-rocm102-constraints.txt \
  'torch[device-gfx1151]==2.13.0+rocm10.2.0' \
  'torchvision[device-gfx1151]==0.28.0+rocm10.2.0' \
  'ultralytics==8.4.194'
uv pip check --python "$venv/bin/python"
