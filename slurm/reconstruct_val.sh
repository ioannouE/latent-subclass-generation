#!/bin/bash
# Reconstruct the CIFAR-100 val images with the frozen autoencoders of a config (scripts/reconstruct_val.py), score them against val and fail if the
# fine evaluator's accuracy on them is below the config's min_fine_acc. From the repo root:
#   CONFIG=configs/recon_256_cifar100.yaml sbatch slurm/reconstruct_val.sh
#SBATCH --job-name=lsgen-recon
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = n_jobs in configs/eval_generation*.yaml
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/recon_256_cifar100.yaml}
EVAL=configs/eval_generation_$(sed -n 's/^labels: *\([a-z0-9_]*\).*/\1/p' $CONFIG).yaml   # of the config's label scheme
MIN=$(awk '/^min_fine_acc:/ {print $2}' $CONFIG)

sets=$(python scripts/reconstruct_val.py --config $CONFIG)
for dir in $sets; do
    python scripts/eval_generation.py --config $EVAL --samples-dir "$dir" --use-case A
    acc=$(awk -F, '$1 == "generated" {print $3}' "reports/cifar100/generation/$(basename "$dir")_A/e1_evaluator.csv")
    echo "$(basename "$dir"): fine accuracy $acc, needed $MIN"
    awk -v a="$acc" -v m="$MIN" 'BEGIN {exit !(a != "" && a >= m)}'
done
