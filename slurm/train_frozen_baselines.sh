#!/bin/bash
# FALCON and GEORGE on the cached frozen features, ksub's protocol (scripts/train_frozen_baselines.py). Submit from the repo root:
#   CONFIG=configs/frozen_baselines_cifar100.yaml sbatch slurm/train_frozen_baselines.sh
# Settings are in configs/frozen_baselines_*.yaml. Needs the frozen features of the backbone (slurm/extract_features.sh).
#SBATCH --job-name=lsgen-frozen-baselines
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/frozen_baselines_cifar100.yaml}

python scripts/train_frozen_baselines.py --config $CONFIG
