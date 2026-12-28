#!/bin/bash
#SBATCH --job-name=cs3-ablate
#SBATCH --partition=cpu
#SBATCH --array=0-17%12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=codex_sprint/iteration3/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/iteration3/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
export MPLCONFIGDIR="$PWD/codex_sprint/iteration3/logs/mpl-$SLURM_JOB_ID"
python -B -u codex_sprint/iteration3/ablate.py "$SLURM_ARRAY_TASK_ID"
