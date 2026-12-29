#!/bin/bash
# Full R1-R5 on test of METHOD = conditional (default), bucsfr_head or bucsfr_image, one task per dataset and seed (CPU). Submit from the repo root:
#   array=$(sbatch --parsable codex_sprint/iteration3/r1_r5.sh)        # or: sbatch --export=ALL,METHOD=bucsfr_head ...
#   sbatch --dependency=afterok:$array codex_sprint/iteration3/r1_r5_report.sh
# Task = dataset + 4 * seed (0 Cars, 1 CIFAR-100, 2 Living-17, 3 Entity-30).
#SBATCH --job-name=cs3-r15
#SBATCH --partition=cpu
#SBATCH --array=0-11%6
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=codex_sprint/iteration3/logs/%x.%A_%a.out
#SBATCH --error=codex_sprint/iteration3/logs/%x.%A_%a.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS  # all cores for the probes; joblib gives its workers one each
export MPLCONFIGDIR="$PWD/codex_sprint/iteration3/logs/mpl-$SLURM_JOB_ID"
python -u codex_sprint/iteration3/r1_r5.py "$SLURM_ARRAY_TASK_ID" "${METHOD:-conditional}"
