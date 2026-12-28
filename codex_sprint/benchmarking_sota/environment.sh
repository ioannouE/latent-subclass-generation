source codex_sprint/iteration2/environment.sh
dir="$PWD/codex_sprint/benchmarking_sota"
export PYTHONPATH="$PWD/codex_sprint/iteration2:$PYTHONPATH"
export MPLCONFIGDIR="$dir/logs/mpl-$SLURM_JOB_ID" NUMBA_CACHE_DIR="$dir/logs/numba-$SLURM_JOB_ID"
export NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
