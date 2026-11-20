#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv sync --locked --python 3.11
export OMP_NUM_THREADS=2
export SDL_VIDEODRIVER=dummy
root="${RECHUNK_ROOT:-artifacts}"
uv run --locked python -m rechunk.data collect --task single_route --root "$root"
uv run --locked pytest -q
uv run --locked python scripts/local/workflow.py --profile smoke --root "$root"
