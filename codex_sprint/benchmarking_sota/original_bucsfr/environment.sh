source codex_sprint/iteration2/environment.sh
dir="$PWD/codex_sprint/benchmarking_sota/original_bucsfr"
export PYTHONPATH="$dir/deps:$dir/upstream:$PWD/codex_sprint/iteration2:$PYTHONPATH"
export MPLCONFIGDIR="$dir/logs/mpl-$SLURM_JOB_ID" NUMBA_NUM_THREADS=1
export PYTHONUNBUFFERED=1
