#!/bin/bash
# Exemplar ksub (docs/EXPERIMENT_EXEMPLAR.md, M2): train every method x seed of the config on the cached frozen features. From the repo root:
#   CONFIG=configs/exemplar_maskcon_new.yaml sbatch slurm/train_exemplar.sh
#SBATCH --job-name=lsgen-exemplar-train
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

CONFIG=${CONFIG:-configs/exemplar_maskcon_new.yaml}
METHODS=${METHODS:-}               # subset of the methods in the config, e.g. "walk"; empty = all

python scripts/train_exemplar.py --config $CONFIG --methods $METHODS
