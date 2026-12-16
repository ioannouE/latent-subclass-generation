#!/bin/bash
# Soft mixture vs k-means on frozen features (docs/EXPERIMENT_SOFT.md, M2; CPU only). Submit from the repo root:
#   CONFIG=configs/soft_maskcon_new.yaml sbatch slurm/compare_clusterings.sh
# Settings are in configs/soft_*.yaml. Run after slurm/extract_features.sh.
#SBATCH --job-name=lsgen-soft
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12        # = n_jobs in configs/soft_*.yaml
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/soft_maskcon_new.yaml}

python scripts/compare_clusterings.py --config $CONFIG
