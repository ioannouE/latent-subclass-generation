set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source activate diffusion
ulimit -c 0
export PYTHONPATH="$PWD/codex_sprint:$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/codex_sprint/iteration2/logs/mpl-$SLURM_JOB_ID"
