#!/bin/bash
#SBATCH --job-name=cs3-testreport
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=codex_sprint/iteration3/logs/%x.%j.out
#SBATCH --error=codex_sprint/iteration3/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
python -u codex_sprint/iteration3/heldout_report.py
