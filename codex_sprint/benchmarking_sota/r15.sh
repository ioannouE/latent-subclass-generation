#!/bin/bash
#SBATCH --job-name=sota-r15
#SBATCH --partition=cpu
#SBATCH --array=0-11%12
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
python -B -u "$dir/measure_r15.py" "$SLURM_ARRAY_TASK_ID"
