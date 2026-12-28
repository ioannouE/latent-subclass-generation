#!/bin/bash
#SBATCH --job-name=sprint
#SBATCH --partition=cpu
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:48:00
#SBATCH --output=codex_sprint/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/logs/%x.%A_%a.err
#SBATCH -A p315

set -eo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
source activate diffusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
datasets=(maskcon_new cifar100)
python -X faulthandler -u codex_sprint/stability.py --config "codex_sprint/configs/${1:-robust}.yaml" --labels "${datasets[$SLURM_ARRAY_TASK_ID]}"
