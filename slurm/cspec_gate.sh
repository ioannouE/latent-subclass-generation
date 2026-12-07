#!/bin/bash
# Gate 2a of the coarse-contrastive spectrum (docs/EXPERIMENT_CSPEC.md), both datasets, CPU only. Submit from the repo root:
#   sbatch slurm/cspec_gate.sh
#SBATCH --job-name=lsgen-cspec-gate
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1             # the rtx partition schedules GPU jobs; the gate itself is CPU only
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = n_jobs in the configs
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIGS="configs/cspec_gate_maskcon_new.yaml configs/cspec_gate_cifar100.yaml"

for c in ${CONFIGS}; do
  python scripts/cspec_gate.py --config $c
done
