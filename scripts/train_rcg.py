"""Train the official RCG (external/rcg, launched unmodified by lsgen/methods/gen/rcg.py) on the train split, in its two stages:
  rdm: the representation diffusion model, label -> embedding of an image (MoCo v3 as published, or `rcg.encoder`). The conditioning label (lsgen.methods.gen.ldm.image_labels:
       the coarse class in the pilot) enters RCG here and only here.
  dit: DiT conditioned on the embedding of each image. It never sees a label, so one DiT serves every conditioning label.
The data is an ImageFolder of the `<crop>_256` crops, one folder per label, conflicting images left out (load_split). RCG applies its own
horizontal flip. A stage whose last checkpoint exists is skipped, and the DiT resumes from its last one: resubmit the same command after a
time-out. GPU:
    CONFIG=configs/gen_rcg_pilot_maskcon_new.yaml sbatch slurm/train_rcg.sh
Output: <out_root>/generation[_<labels>]/<run>/ with labels.json, rdm/{config.yaml, checkpoint-<e>.pth} and dit/checkpoint-<e>.pth; checkpoint e
is after (e + 1) x ckpt_every steps.
"""
import argparse
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import yaml

from lsgen.data.labels import load_labels, suffix
from lsgen.data.splits import load_split
from lsgen.methods.gen.ldm import image_labels, runs, write_imagefolder
from lsgen.utils import REPO_ROOT, git_hash, load_config, setup_logging

log = logging.getLogger("train_rcg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_rcg_pilot_maskcon_new.yaml")
    ap.add_argument("--seed", type=int, help="train only this seed of the config (default: every seed)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, derived, sfx = cfg["rcg"], Path(dcfg["derived_root"]), suffix(cfg["labels"], dcfg)
    repo = REPO_ROOT / R["repo"]
    meta = load_labels(derived, dcfg["data_root"], cfg["labels"])[["make_id"]]
    ids = load_split(Path(dcfg["data_root"]) / "splits", "train", labels=cfg["labels"])
    coarse = meta.make_id.loc[ids].to_numpy()

    for seed, run in runs(cfg, "rcg"):
        if args.seed is not None and seed != args.seed:
            continue
        out = Path(cfg["out_root"]) / f"generation{sfx}" / run
        label, pairs = image_labels(cfg, derived, ids, coarse, seed)
        write_imagefolder(out / "imagefolder" / "train", derived / f"{cfg['crop']}_{cfg.get('source_size', R['image_size'])}", ids, label)
        (out / "labels.json").write_text(json.dumps({"seed": seed, "pairs": pairs.tolist(), "train_counts": np.bincount(label).tolist(),
                                                      "config": cfg["_config_path"], "git_hash": git_hash()}))
        rdm_cfg = yaml.safe_load((repo / R["rdm"]["config"]).read_text())
        rdm_cfg["model"]["params"]["cond_stage_config"]["params"]["n_classes"] = len(pairs)
        dim = R["encoder"]["dim"]
        rdm_cfg["model"]["params"]["channels"] = dim
        rdm_cfg["model"]["params"]["unet_config"]["params"] |= {"in_channels": dim, "out_channels": dim}
        rdm_cfg["model"]["params"]["pretrained_enc_config"]["params"] |= {
            "pretrained_enc_arch": R["encoder"]["arch"], "pretrained_enc_path": R["encoder"]["weights"], "proj_dim": dim}
        (out / "rdm").mkdir(exist_ok=True)
        (out / "rdm" / "config.yaml").write_text(yaml.safe_dump(rdm_cfg))
        log.info("%s: %d train images, %d labels", run, len(ids), len(pairs))

        last = {s: out / s / f"checkpoint-{R[s]['steps'] // R[s]['ckpt_every'] - 1}.pth" for s in ("rdm", "dit")}
        extra = {"rdm": ["--config", out / "rdm" / "config.yaml", "--input_size", R["image_size"]],
                 "dit": ["--rep_cond", "--rep_dim", R["encoder"]["dim"], "--pretrained_enc_arch", R["encoder"]["arch"], "--pretrained_enc_path",
                         R["encoder"]["weights"], "--pretrained_rdm_cfg", out / "rdm" / "config.yaml", "--pretrained_rdm_ckpt", last["rdm"],
                         "--dit_model", R["dit"]["model"], "--image_size", R["image_size"], "--eval_freq", 1, "--save_last_freq", 1,
                         "--resume", out / "dit"]}  # the RDM is only loaded by main_dit.py for its own sampling, which is skipped
        for s in ("rdm", "dit"):
            if last[s].exists():
                log.info("%s %s: done", run, s)
                continue
            S = R[s]
            cmd = ["torchrun", "--standalone", f"--nproc_per_node={R['gpus']}", "-m", "lsgen.methods.gen.rcg", repo, REPO_ROOT / R["libs"],
                   R["encoder"]["arch"], f"main_{s}.py", S["ckpt_every"] * S["global_batch_size"], "--data_path", out / "imagefolder", "--output_dir", out / s,
                   "--epochs", S["steps"] // S["ckpt_every"], "--batch_size", S["global_batch_size"] // R["gpus"], "--lr", S["lr"],
                   "--weight_decay", S["weight_decay"], "--num_workers", R["num_workers"], "--seed", seed, *extra[s]]
            subprocess.run([str(c) for c in cmd], check=True)


if __name__ == "__main__":
    main()
