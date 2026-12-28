#!/bin/bash
#SBATCH --job-name=cs3-test
#SBATCH --partition=cpu
#SBATCH --array=0-35%12
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=04:00:00
#SBATCH --output=codex_sprint/iteration3/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/iteration3/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
export MPLCONFIGDIR="$PWD/codex_sprint/iteration3/logs/mpl-$SLURM_JOB_ID"
python -B -u codex_sprint/iteration3/heldout.py "$SLURM_ARRAY_TASK_ID"
