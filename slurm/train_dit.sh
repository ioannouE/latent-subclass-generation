#!/bin/bash
# Train the official DiT (external/DiT) on the train split, every seed of the config (scripts/train_dit.py). Submit from the repo root:
#   CONFIG=configs/gen_dit_pilot_maskcon_new.yaml sbatch slurm/train_dit.sh
#   CONFIG=configs/gen_dit_coarse_maskcon_new.yaml SEED=0 sbatch slurm/train_dit.sh   (a ladder rung: one job per seed)
# then sample and score: CONFIG=... sbatch --dependency=afterok:<this job> slurm/sample_dit.sh
#SBATCH --job-name=lsgen-train-dit
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:4             # = dit.gpus
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32        # = dit.gpus x dit.num_workers
#SBATCH --mem=128G              # rtx needs 24-192G per GPU: 32G x 4
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/gen_dit_pilot_maskcon_new.yaml}
SEED=${SEED:-}                      # one seed of the config's `seeds` (one job per seed); empty = all

python scripts/train_dit.py --config $CONFIG ${SEED:+--seed $SEED}
