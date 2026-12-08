#!/bin/bash
# Part-correspondence re-ranking gate (docs/EXPERIMENT_PATCHMATCH.md). Submit from the repo root:
#   sbatch slurm/patch_rerank.sh                                                  (primary arm, 448 px)
#   CONFIG=configs/patch_rerank_maskcon_new_224.yaml sbatch slurm/patch_rerank.sh  (224 px arm)
#   CONFIG=configs/patch_rerank_maskcon_new_quick.yaml sbatch slurm/patch_rerank.sh (smoke test)
#SBATCH --job-name=lsgen-patch-rerank
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8         # = num_workers / n_jobs in the configs
#SBATCH --mem=64G                 # 448 px tokens of the train split: 11.6 GB, held twice while caching
#SBATCH --time=04:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/patch_rerank_maskcon_new.yaml}

python scripts/patch_rerank.py --config $CONFIG
