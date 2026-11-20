#!/usr/bin/env bash
# Rebuild the release review from explicit completed stages in this checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${RECHUNK_ROOT:-artifacts}"
python -m rechunk.visualization.data_gallery render --root "$root"
for manifest in smoke-29c9c4c0b02d local_pilot-e7f3147b1e03 pilot-63fcf6f1f574; do
    python -m rechunk render --plan "$root/manifests/$manifest/plan.json"
done
python -m rechunk.reporting.release --root "$root" --out .
