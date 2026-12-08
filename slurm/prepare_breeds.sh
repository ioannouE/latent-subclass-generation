#!/bin/bash
# BREEDS benchmark, data milestone (docs/DATA_BREEDS.md): hierarchy, centre crops, splits, SSCD duplicate audit, metadata, report of one
# subset. Submit from the repo root once the ImageNet mirror is downloaded (docs/DATA_BREEDS.md):
#   sbatch slurm/prepare_breeds.sh                                            # Living-17
#   CONFIG=configs/data_breeds_entity30.yaml sbatch slurm/prepare_breeds.sh   # Entity-30
#SBATCH --job-name=lsgen-prepare-breeds
#SBATCH --partition=rtx           # the duplicates stage runs SSCD on the GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = num_workers in configs/data_breeds_*.yaml
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/data_breeds_living17.yaml}
STAGES=${STAGES:-"raw splits duplicates finalize report"}

python scripts/prepare_breeds.py --config ${CONFIG} --stages ${STAGES}
