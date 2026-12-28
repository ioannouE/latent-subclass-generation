#!/bin/bash
#SBATCH --job-name=cs2-a2f
#SBATCH --partition=rtx
#SBATCH --array=0-11%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=codex_sprint/iteration2/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/iteration2/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
python -X faulthandler -u codex_sprint/iteration2/fit_head.py "$SLURM_ARRAY_TASK_ID"
