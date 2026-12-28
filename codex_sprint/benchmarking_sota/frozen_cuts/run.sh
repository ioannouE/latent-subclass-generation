#!/bin/bash
#SBATCH --job-name=cuts-dino
#SBATCH --partition=cpu
#SBATCH --array=0-23%6
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/frozen_cuts/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/frozen_cuts/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
dir="$dir/frozen_cuts"
export MPLCONFIGDIR="$dir/logs/mpl-$SLURM_JOB_ID"
python -B -u "$dir/experiment.py" "$SLURM_ARRAY_TASK_ID"
