#!/bin/bash
# Train the official RCG (external/rcg) on the train split: the embedding generator (RDM), then the embedding-conditioned DiT
# (scripts/train_rcg.py). Finished stages are skipped and the DiT resumes: after a time-out, submit the same command again. From the repo root:
#   CONFIG=configs/gen_rcg_pilot_maskcon_new.yaml sbatch slurm/train_rcg.sh
#   CONFIG=configs/gen_rcg_coarse_maskcon_new.yaml SEED=0 sbatch slurm/train_rcg.sh   (a rung: one job per seed)
# then sample and score: CONFIG=... sbatch --dependency=afterok:<this job> slurm/sample_rcg.sh
# Once, before the first run: git submodule update --init external/rcg
#   pip install --no-deps --target external/rcg_libs timm==0.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
#   MoCo v3 ViT-B weights (rcg.encoder.weights): https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/vit-b-300ep.pth.tar
#SBATCH --job-name=lsgen-train-rcg
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:4             # = rcg.gpus
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32        # = rcg.gpus x rcg.num_workers
#SBATCH --mem=128G              # rtx needs 24-192G per GPU: 32G x 4
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/gen_rcg_pilot_maskcon_new.yaml}
SEED=${SEED:-}                      # one seed of the config's `seeds` (one job per seed); empty = all

python scripts/train_rcg.py --config $CONFIG ${SEED:+--seed $SEED}
