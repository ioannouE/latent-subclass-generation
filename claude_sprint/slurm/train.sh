#!/bin/bash
# Step 3 of the sprint: every arm of one dataset and seed per array task (tasks 0-2 Cars, 3-5 CIFAR-100). From the repo root:
#   CONFIG=claude_sprint/configs/train.yaml sbatch claude_sprint/slurm/train.sh
#SBATCH --job-name=claude-sprint-train
#SBATCH --partition=a100
#SBATCH --array=0-5%4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=claude_sprint/logs/%x.%A_%a.out
#SBATCH --error=claude_sprint/logs/%x.%A_%a.err
#SBATCH -A p315                     # accounting project

set -eo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

DATASETS=(cars cifar100 living17 entity30)   # tasks 0-2, 3-5, 6-8, 9-11
python -u claude_sprint/train.py --config ${CONFIG:-claude_sprint/configs/train.yaml} --dataset ${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]} --seed $((SLURM_ARRAY_TASK_ID % 3))
