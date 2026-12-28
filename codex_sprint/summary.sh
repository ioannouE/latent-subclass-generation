#!/bin/bash
#SBATCH --job-name=sprint-report
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:04:00
#SBATCH --output=codex_sprint/logs/%x.%j.out
#SBATCH --error=codex_sprint/logs/%x.%j.err
#SBATCH -A p315
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate diffusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python codex_sprint/metrics/eval/summarize.py
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/codex_sprint/logs/matplotlib"
python codex_sprint/metrics/eval/plot.py
