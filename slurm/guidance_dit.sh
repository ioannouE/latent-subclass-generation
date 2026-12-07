#!/bin/bash
# DiT guidance sweep, one rung per job: re-sample the trained checkpoints at every guidance scale of the config (scripts/sample_dit.py), score
# each set against val (use case A), then summarise every rung scored so far. Submit from the repo root, one job per rung:
#   for r in coarse cluster_simclr cluster_dinov3_large cluster_ksub oracle; do CONFIG=configs/gen_dit_guidance_${r}_maskcon_new.yaml sbatch slurm/guidance_dit.sh; done
#SBATCH --job-name=lsgen-guidance-dit
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16        # = n_jobs in configs/eval_generation*.yaml
#SBATCH --mem=64G
#SBATCH --time=12:00:00           # 15 sets (5 w x 3 seeds), ~17 min each
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#SBATCH -A p315                     # accounting project

set -euo pipefail
cd /nvme/h/eioannou/code/latent-subclass-generation
source activate diffusion

CONFIG=${CONFIG:-configs/gen_dit_guidance_coarse_maskcon_new.yaml}
EVAL=configs/eval_generation_maskcon_new.yaml

for dir in $(python scripts/sample_dit.py --config $CONFIG); do
    python scripts/eval_generation.py --config $EVAL --samples-dir "$dir" --use-case A
done
python scripts/summarize_guidance.py --configs configs/gen_dit_guidance_*_maskcon_new.yaml
