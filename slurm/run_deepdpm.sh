#!/bin/bash
# DeepDPM inside each coarse class on frozen features, then its scores (CPU only). Submit from the repo root:
#   CONFIG=configs/deepdpm_maskcon_new.yaml sbatch slurm/run_deepdpm.sh     (and configs/deepdpm_cifar100.yaml)
# Runs in the `diffusion` env. Once, from the repo root: git clone https://github.com/BGU-CS-VIL/DeepDPM external/DeepDPM (commit 95c9376), and its three
# pinned pure-Python packages next to it (diffusion itself is not changed):
#   pip install --no-deps --target external/deepdpm_libs pytorch-lightning==1.2.10 torchmetrics==0.2.0 kmeans-pytorch==0.3
#SBATCH --job-name=lsgen-deepdpm
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20        # = n_jobs in configs/deepdpm_*.yaml
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion
export OMP_NUM_THREADS=1 MPLBACKEND=Agg

CONFIG=${CONFIG:-configs/deepdpm_maskcon_new.yaml}

python scripts/run_deepdpm.py --config $CONFIG
python scripts/summarize_deepdpm.py --config $CONFIG
