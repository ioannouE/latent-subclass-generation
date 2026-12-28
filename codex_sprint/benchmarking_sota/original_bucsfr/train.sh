#!/bin/bash
#SBATCH --job-name=buc-train
#SBATCH --partition=a100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/original_bucsfr/environment.sh
torchrun --standalone --nproc-per-node=2 "$dir/train.py" "$SLURM_ARRAY_TASK_ID" "$1"
