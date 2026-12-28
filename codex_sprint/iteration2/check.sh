#!/bin/bash
#SBATCH --job-name=cs2-check
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:06:00
#SBATCH --output=codex_sprint/iteration2/logs/%x.%j.out
#SBATCH --error=codex_sprint/iteration2/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
python -m pytest -p no:cacheprovider -q codex_sprint/test_sprint.py codex_sprint/iteration2/test_iteration2.py
