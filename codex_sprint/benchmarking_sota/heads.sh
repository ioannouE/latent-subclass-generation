#!/bin/bash
#SBATCH --job-name=sota-heads
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --array=0-47%3
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
python -B -u "$dir/run.py" heads "$SLURM_ARRAY_TASK_ID"
