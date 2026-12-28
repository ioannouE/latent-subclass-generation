#!/bin/bash
#SBATCH --job-name=cuts-report
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=codex_sprint/benchmarking_sota/frozen_cuts/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/frozen_cuts/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
dir="$dir/frozen_cuts"
export MPLCONFIGDIR="$dir/logs/mpl-$SLURM_JOB_ID"
python -B -u "$dir/report.py"
