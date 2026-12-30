#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

uv lock --check

read -r -a EXTRA_SYNC_ARGS <<< "${UV_WORKSPACE_SYNC_ARGS:---no-install-package torch}"

# `uv sync --no-install-package <pkg>` skips <pkg> itself but still installs its
# transitive dependencies (e.g. ~3.1 GB of torch's CUDA/triton wheels). Derive
# packages reachable only through excluded packages from uv.lock so CPU workspace
# checks skip unused GPU wheels without duplicating the lockfile in ci.yml.
if command -v python3 >/dev/null 2>&1; then
  extra_exclusions="$(python3 scripts/uv_lock_exclusions.py "${EXTRA_SYNC_ARGS[@]}")"
  while IFS= read -r pkg; do
    [[ -n "$pkg" ]] && EXTRA_SYNC_ARGS+=(--no-install-package "$pkg")
  done <<< "$extra_exclusions"
fi

uv sync --frozen "${EXTRA_SYNC_ARGS[@]}"

uv run --frozen --no-sync python - <<'PY'
import sys

import datasets
import gguf
import huggingface_hub
import jinja2
import numpy
import transformers

print("workspace import OK from repo root")
PY

(
  cd server
  uv run --frozen --no-sync python - <<'PY'
from pathlib import Path
import sys

root_venv = Path("..").resolve() / ".venv"
assert Path(sys.prefix).resolve() == root_venv, (sys.prefix, root_venv)

print("workspace discovery OK from server/")
PY
)
