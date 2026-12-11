#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv" PYTHONNOUSERSITE=1
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics"
unset PYTHONPATH
if [[ ! -e /opt/rocm/extras-10/lib/migraphx/lib/libmigraphx.so.2019000 ]]; then
  echo 'System MIGraphX 2.19.0 is required under /opt/rocm/extras-10/lib.' >&2
  exit 1
fi
python=3.14
if [[ -x "$PWD/.python/cpython-3.14.11-local/bin/python3" ]]; then
  python="$PWD/.python/cpython-3.14.11-local/bin/python3"
fi
venv="$PWD/.venv-migraphx-rocm102"
if [[ ! -x "$venv/bin/python" ]]; then
  uv venv --python "${PYTHON_FOR_MIGRAPHX:-$python}" "$venv"
fi
uv pip install --python "$venv/bin/python" --index https://stable.repo.amd.com/rocm/whl-next/ \
  'torch[device-gfx1151]==2.13.0+rocm10.2.0' 'torchvision[device-gfx1151]==0.28.0+rocm10.2.0'
# Pin torch so Ultralytics cannot replace the ROCm build.
uv pip install --python "$venv/bin/python" --index https://stable.repo.amd.com/rocm/whl-next/ \
  --constraint scripts/migraphx-rocm102-constraints.txt 'ultralytics==8.4.194' 'onnx==1.23.2' 'onnxslim==0.1.98' 'flatbuffers==25.12.19'
uv pip install --python "$venv/bin/python" \
  --index https://stable.repo.amd.com/rocm/onnxruntime/whl-next/ 'onnxruntime==1.29.0'
# The provider declares a MIGraphX wheel dependency. Its native libraries come from the system.
uv pip install --python "$venv/bin/python" --no-deps \
  --index https://stable.repo.amd.com/rocm/onnxruntime/whl-next/ 'onnxruntime-ep-migraphx==1.0.0+rocm10.2.0'
"$venv/bin/python" - <<'PY'
import importlib.metadata as m
import torch, onnxruntime
from ultralytics.nn.backends.onnx import ONNXBackend
assert torch.__version__ == '2.13.0+rocm10.2.0', torch.__version__
print('onnxruntime-ep-migraphx', m.version('onnxruntime-ep-migraphx'))
print('torch', torch.__version__, 'onnxruntime', onnxruntime.__version__)
PY
