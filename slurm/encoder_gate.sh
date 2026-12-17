#!/bin/bash
# Second-encoder gate (docs/EXPERIMENT_SECOND_ENCODER.md; CPU only, reads cached embeddings). Submit from the repo root:
#   sbatch slurm/encoder_gate.sh
# Settings are in configs/encoder_gate.yaml. Run after slurm/extract_features.sh (DINOv3-L and CLIP-L are cached on every benchmark).
#SBATCH --job-name=lsgen-encoder-gate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12        # = n_jobs in configs/encoder_gate.yaml
#SBATCH --mem=128G                # Entity-30: 276k train embeddings per encoder
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/encoder_gate.yaml}

python scripts/encoder_gate.py --config $CONFIG
