#!/bin/bash
# Step 2: fine-tune the representation baselines (SupCon, SimCLR, SupCon+SimCLR, MaskCon, FALCON) and NHP on a GPU. Submit from the repo root:
#   sbatch slurm/train_repr.sh
#   CONFIG=configs/repr_nhp.yaml METHODS="nhp" sbatch slurm/train_repr.sh      (NHP; the variables are passed to the job)
# Settings are in configs/repr_baselines.yaml / configs/repr_nhp.yaml. Run after slurm/prepare_data.sh (needs only the stored crops; FALCON also the frozen
# features of the backbone, slurm/extract_features.sh).
#SBATCH --job-name=lsgen-repr-train
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8         # = num_workers in configs/repr_baselines.yaml
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/repr_baselines.yaml}   # configs/repr_baselines_maskcon.yaml for the MaskCon label scheme, configs/repr_nhp.yaml for NHP
METHODS=${METHODS:-}               # subset of the methods in the config, e.g. "maskcon falcon"; empty = all
SEEDS=${SEEDS:-}                   # subset of the seeds in the config, e.g. "1" (one seed per job when 3 do not fit in 24 h); empty = all

python scripts/train_repr.py --config $CONFIG --methods $METHODS --seeds $SEEDS
