#!/bin/bash
#SBATCH --job-name=buc-score
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/original_bucsfr/environment.sh
python -B -u "$dir/score_bucsfr.py" "$SLURM_ARRAY_TASK_ID"
