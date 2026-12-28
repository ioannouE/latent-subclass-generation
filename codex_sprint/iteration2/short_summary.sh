#!/bin/bash
#SBATCH --job-name=cs2-shortsum
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:06:00
#SBATCH --output=codex_sprint/iteration2/logs/%x.%j.out
#SBATCH --error=codex_sprint/iteration2/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
python -u codex_sprint/iteration2/short_summary.py
