"""Train the official REPA (external/REPA, sihyun-yu/REPA at 67f7145: SiT with its block-`encoder_depth` tokens aligned to frozen DINOv2 patch tokens),
unmodified, on the train split. The training data is written in its own format (lsgen.methods.gen.ldm.write_repa_data): the `<crop>_256` crops,
conflicting images left out (load_split), labelled by lsgen.methods.gen.ldm.image_labels, with SD-VAE posteriors as its preprocessing
computes them. Its label table keeps 1000 entries, because its samplers hard-code 1000 as the null label; ours use the first n_labels. GPU:
    CONFIG=configs/gen_repa_pilot_maskcon_new.yaml sbatch slurm/train_repa.sh
Output: <out_root>/generation[_<labels>]/<run>/ with labels.json, data/ and results/checkpoints/<step>.pt.
"""
import argparse
import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from lsgen.data.labels import load_labels, suffix
from lsgen.data.splits import load_split
from lsgen.methods.gen.ldm import image_labels, runs, write_repa_data
from lsgen.utils import REPO_ROOT, git_hash, load_config, setup_logging

log = logging.getLogger("train_repa")


def vae_moments(device):
    """REPA's preprocessing (preprocessing/encoders.py): mean and standard deviation of the sd-vae-ft-mse posterior, stacked on the channels."""
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    @torch.no_grad()
    def encode(x):
        d = vae.encode(x.to(device) * 2 - 1).latent_dist
        return torch.cat([d.mean, d.std], 1)
    return encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_repa_pilot_maskcon_new.yaml")
    ap.add_argument("--seed", type=int, help="train only this seed of the config (default: every seed)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, derived, sfx = cfg["repa"], Path(dcfg["derived_root"]), suffix(cfg["labels"], dcfg)
    meta = load_labels(derived, dcfg["data_root"], cfg["labels"])[["make_id"]]
    ids = load_split(Path(dcfg["data_root"]) / "splits", "train", labels=cfg["labels"])
    coarse = meta.make_id.loc[ids].to_numpy()

    for seed, run in runs(cfg, "repa"):
        if args.seed is not None and seed != args.seed:
            continue
        out = Path(cfg["out_root"]) / f"generation{sfx}" / run
        label, pairs = image_labels(cfg, derived, ids, coarse, seed)
        write_repa_data(out / "data", derived / f"{cfg['crop']}_{cfg.get('source_size', R['image_size'])}", ids, label,
                        vae_moments("cuda"), R["image_size"])
        (out / "labels.json").write_text(json.dumps({"seed": seed, "pairs": pairs.tolist(), "train_counts": np.bincount(label).tolist(),
                                                      "config": cfg["_config_path"], "git_hash": git_hash()}))
        torch.cuda.empty_cache()
        log.info("%s: %d train images, %d labels", run, len(ids), len(pairs))
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={R['gpus']}", REPO_ROOT / R["repo"] / "train.py", "--allow-tf32",
               "--mixed-precision", "fp16", "--seed", seed, "--path-type", "linear", "--prediction", "v", "--weighting", "uniform",
               "--model", R["model"], "--enc-type", R["enc_type"], "--proj-coeff", R["proj_coeff"], "--encoder-depth", R["encoder_depth"],
               "--output-dir", out, "--exp-name", "results", "--data-dir", out / "data", "--batch-size", R["global_batch_size"],
               "--max-train-steps", R["steps"], "--epochs", R["steps"], "--checkpointing-steps", R["ckpt_every"], "--sampling-steps", R["steps"],
               "--num-workers", R["num_workers"]]  # epochs: only an upper bound; sampling-steps: its preview images, unused
        subprocess.run([str(c) for c in cmd], check=True, env=os.environ | {"WANDB_MODE": "disabled"})  # its logger would upload to wandb.ai


if __name__ == "__main__":
    main()
