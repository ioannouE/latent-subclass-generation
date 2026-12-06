#!/bin/bash
# Label-free K estimators for ksub on frozen features (CPU only). Submit from the repo root:
#   CONFIG=configs/kest_maskcon_new.yaml sbatch slurm/compare_k_estimators.sh     (and configs/kest_cifar100.yaml)
# Settings are in configs/kest_*.yaml. Run after slurm/extract_features.sh.
#SBATCH --job-name=lsgen-kest
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = n_jobs in configs/kest_*.yaml
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/kest_maskcon_new.yaml}

python scripts/compare_k_estimators.py --config $CONFIG
