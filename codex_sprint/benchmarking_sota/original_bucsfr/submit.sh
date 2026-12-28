#!/bin/bash
# From the project root, after successful reference and GPU checks.
set -euo pipefail
dir=codex_sprint/benchmarking_sota/original_bucsfr
log="$dir/logs/submissions-$(date +%Y%m%d-%H%M%S).txt"
exec > >(tee -a "$log") 2>&1
# Stages retain the global epoch and cosine schedule across the 24-hour limit.
train_ids=(0-11 2,3,6,7,10,11 3,7,11 3,7,11 3,7,11)
eval_ids=(0,1,4,5,8,9 2,6,10 '' '' 3,7,11)
dependency=()
reports=()
for stage in 0 1 2 3 4; do
    train=$(sbatch --parsable --array="${train_ids[stage]}%2" "${dependency[@]}" "$dir/train.sh" "$stage")
    echo "Training stage $stage $train"
    dependency=("--dependency=aftercorr:$train")
    if [[ -n "${eval_ids[stage]}" ]]; then
        score=$(sbatch --parsable --array="${eval_ids[stage]}%3" "${dependency[@]}" "$dir/score.sh")
        echo "Scoring stage $stage $score"
        reports+=("$score")
    fi
done
join=$(IFS=:; echo "${reports[*]}")
sbatch --dependency=afterok:"$join" "$dir/summarize.sh"
