#!/bin/bash
#SBATCH --job-name=buc-summary
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/original_bucsfr/environment.sh
python -B -u "$dir/summarize.py"
