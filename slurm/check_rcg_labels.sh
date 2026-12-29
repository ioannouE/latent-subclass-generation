#!/bin/bash
# Which stage of the RCG pilot loses the coarse class (scripts/check_rcg_labels.py; val only). Submit from the repo root:
#   sbatch slurm/check_rcg_labels.sh
#SBATCH --job-name=lsgen-check-rcg
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/gen_rcg_pilot_maskcon_new.yaml}

python scripts/check_rcg_labels.py --config $CONFIG
python scripts/check_rcg_labels.py --config $CONFIG --score-images   # its own process: another timm version
