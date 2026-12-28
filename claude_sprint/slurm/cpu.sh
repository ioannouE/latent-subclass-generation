#!/bin/bash
# CPU step of the sprint, one array task per dataset and seed. From the repo root:
#   SCRIPT=gate CONFIG=claude_sprint/configs/gate.yaml sbatch claude_sprint/slurm/cpu.sh
#SBATCH --job-name=claude-sprint
#SBATCH --partition=a100   # CPUs only, no GPU requested (as slurm/rescore_repr.sh)
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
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
python -u claude_sprint/$SCRIPT.py --config $CONFIG --dataset ${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]} --seed $((SLURM_ARRAY_TASK_ID % 3))
