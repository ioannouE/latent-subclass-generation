#!/bin/bash
#SBATCH --job-name=cs2-short
#SBATCH --partition=cpu
#SBATCH --array=0-5%4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=codex_sprint/iteration2/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/iteration2/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
python -X faulthandler -u codex_sprint/iteration2/short.py "$SLURM_ARRAY_TASK_ID"
