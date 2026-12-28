#!/bin/bash
#SBATCH --job-name=buc-ref
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/original_bucsfr/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/original_bucsfr/environment.sh
python -B -u "$dir/validate_reference.py"
