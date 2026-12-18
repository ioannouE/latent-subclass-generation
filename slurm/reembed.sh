#!/bin/bash
# Rebuild deleted embedding CSVs of ksub / exemplar / geosub runs from their checkpoints (CPU only). Submit from the repo root:
#   FOLDERS="<derived_root>/features/<run>_<size> ..." sbatch slurm/reembed.sh
# See scripts/reembed.py: keep the .json manifests when deleting the .csv files.
# CPU only: `sbatch -p a100 ...` runs it on a GPU node's CPUs without a GPU (b200 / rtx accept only jobs that request a GPU).
#SBATCH --job-name=lsgen-reembed
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

python scripts/reembed.py $FOLDERS
