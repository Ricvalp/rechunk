#!/usr/bin/env bash
# Build the original-data development milestone on one CUDA device.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${RECHUNK_ROOT:-artifacts}"
export SDL_VIDEODRIVER=dummy
uv sync --locked --inexact --python 3.11
python_bin=.venv/bin/python
"$python_bin" -m rechunk.data prepare --task pusht --root "$root"
for task in single_route two_routes; do
    "$python_bin" -m rechunk.data collect --task "$task" --root "$root"
done
for task in pusht single_route two_routes; do
    "$python_bin" -m rechunk.data verify --task "$task" --root "$root"
done
"$python_bin" -m rechunk.visualization.data_gallery all --root "$root"
"$python_bin" -m pytest -q
"$python_bin" scripts/local/workflow.py --profile local_pilot --root "$root"
run_id=local_pilot-e7f3147b1e03
"$python_bin" -m rechunk.reporting.milestone --plan "$root/manifests/$run_id/plan.json" --out "$root/reports/$run_id"
