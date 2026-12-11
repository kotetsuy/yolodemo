#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime_env.sh
prepare_web_env
if [[ ! -f models/npu/selection.json ]]; then
  ./create_models.sh
fi
export PYTHONDONTWRITEBYTECODE=1
exec .venv-web/bin/python -m app.server "$@"
