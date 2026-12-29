#!/bin/bash
# Train the official REPA (external/REPA) on the train split (scripts/train_repa.py). Submit from the repo root:
#   CONFIG=configs/gen_repa_pilot_maskcon_new.yaml sbatch slurm/train_repa.sh
# then sample and score: CONFIG=... sbatch --dependency=afterok:<this job> slurm/sample_repa.sh
# Once, before the first run, on the login node: git submodule update --init external/REPA
#   python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')"   (the four processes would download it at once)
#SBATCH --job-name=lsgen-train-repa
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:4             # = repa.gpus
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32        # = repa.gpus x repa.num_workers
#SBATCH --mem=128G              # rtx needs 24-192G per GPU: 32G x 4
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/gen_repa_pilot_maskcon_new.yaml}
SEED=${SEED:-}                      # one seed of the config's `seeds` (one job per seed); empty = all

python scripts/train_repa.py --config $CONFIG ${SEED:+--seed $SEED}
