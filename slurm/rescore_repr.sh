#!/bin/bash
# Recompute some R-tables of existing results with each run's recorded config (scripts/rescore_repr.py; CPU only). Submit from the repo root:
#   TABLES=r2_khat RUNS="reports/repr_maskcon_new/dinov3_*_256" sbatch slurm/rescore_repr.sh
# Resubmitting the same command continues where a job stopped (tables already at the current git hash are skipped).
# CPU only: `sbatch -p a100 ...` runs it on a GPU node's CPUs without a GPU (b200 / rtx accept only jobs that request a GPU).
#SBATCH --job-name=lsgen-rescore
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = n_jobs of the eval configs
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

TABLES=${TABLES:-r2_khat}

python scripts/rescore_repr.py --tables $TABLES -- $RUNS
