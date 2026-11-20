#!/usr/bin/env bash
#SBATCH --signal=B:USR1@90
#SBATCH --requeue
set -euo pipefail
# The array manifest and project are already present on the shared filesystem.
# exec preserves the batch process' PID for checkpoint-on-signal handlers.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export SDL_VIDEODRIVER=dummy
exec .venv/bin/python scripts/slurm/worker.py "$1" "$2" "$SLURM_ARRAY_TASK_ID"
