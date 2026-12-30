#!/bin/bash
# Reconstruct the val images with the frozen autoencoders of a config (scripts/reconstruct_val.py) and score them against val. From the repo root:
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

sets=$(python scripts/reconstruct_val.py --config $CONFIG)
for dir in $sets; do
    python scripts/eval_generation.py --config $EVAL --samples-dir "$dir" --use-case A
done
