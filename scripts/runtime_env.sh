#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Source from the repository root.
export YOLODEMO_GPU_ENGINE="${YOLODEMO_GPU_ENGINE:-migraphx}"

prepare_web_env() {
  if [[ ! -x .venv-web/bin/python ]]; then
    local web_python=3.15
    if [[ -x "$PWD/.python/cpython-3.15.3-local/bin/python3" ]]; then
      web_python="$PWD/.python/cpython-3.15.3-local/bin/python3"
    fi
    UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.python" \
      uv venv --python "${PYTHON_FOR_YOLODEMO_WEB:-$web_python}" .venv-web
  fi
  if ! .venv-web/bin/python -c 'import numpy, cv2, pyudev, yaml' >/dev/null 2>&1; then
    UV_CACHE_DIR="$PWD/.cache/uv" uv pip install --python .venv-web/bin/python -r requirements.txt
  fi
}
