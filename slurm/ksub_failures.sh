#!/bin/bash
# Failure figures of the best ksub runs on test against frozen DINOv3-L (scripts/ksub_failures.py). CPU only. Submit from the repo root:
#   CONFIG=configs/ksub_failures_maskcon_new.yaml sbatch slurm/ksub_failures.sh   # also _cifar100, _make, and each with _unknown_k
# Needs the cached test/train embeddings and ksub_clusters of every run in the config.
#SBATCH --job-name=lsgen-ksub-failures
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G                  # CIFAR-100: 45k x 1024 train embeddings per run
#SBATCH --time=02:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/ksub_failures_maskcon_new.yaml}

python scripts/ksub_failures.py --config $CONFIG
