#!/bin/bash
#SBATCH --job-name=buc-check
#SBATCH --partition=a100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=00:20:00
#SBATCH --output=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/original_bucsfr/environment.sh
torchrun --standalone --nproc-per-node=2 "$dir/train.py" 0 0 --smoke
