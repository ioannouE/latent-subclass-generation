#!/bin/bash
#SBATCH --job-name=cs2-refresh
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=codex_sprint/iteration2/logs/%x.%j.out
#SBATCH --error=codex_sprint/iteration2/logs/%x.%j.err
#SBATCH -A p315
source codex_sprint/iteration2/environment.sh
dir=codex_sprint/iteration2
for stage in test val pilot scale; do
    python -u "$dir/summarize.py" "$stage"
done
python "$dir/short_summary.py"
python "$dir/compare_r15.py"
