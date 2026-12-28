#!/bin/bash
#SBATCH --job-name=sota-discovery
#SBATCH --partition=cpu
#SBATCH --array=0-47%4
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
export NUMBA_CACHE_DIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sota-numba.XXXXXXXX")"
python -B -u "$dir/run.py" discovery "$SLURM_ARRAY_TASK_ID"
