#!/bin/bash
# Rebuild comparison/{REPORT,UNKNOWN_K}.md from the completed evaluations (CPU, minutes). Submit from the repo root.
#SBATCH --job-name=sota-comparison
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=codex_sprint/benchmarking_sota/logs/%x.%j.out
#SBATCH --error=codex_sprint/benchmarking_sota/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/benchmarking_sota/environment.sh
python -B -u "$dir/comprehensive_r15.py"
python -B -u "$dir/unknown_k.py"
