#!/bin/bash
#SBATCH --job-name=sota-smoke
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=codex_sprint/benchmarking_sota/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
python -B -u "$dir/check_heads.py"
