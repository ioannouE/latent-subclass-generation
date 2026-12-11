#!/bin/bash
# Exemplar gate (docs/EXPERIMENT_EXEMPLAR.md, milestone 0). CPU only, reads cached embeddings. Submit from the repo root:
#   sbatch slurm/exemplar_gate.sh
#   CONFIG=configs/exemplar_map.yaml sbatch slurm/exemplar_gate.sh   (the same scores for the trained embeddings)
#SBATCH --job-name=lsgen-exemplar-gate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8         # = n_jobs in configs/exemplar_gate.yaml
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/exemplar_gate.yaml}

python scripts/exemplar_gate.py --config $CONFIG
