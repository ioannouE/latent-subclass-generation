"""Sample use-case-A sets from the REPA checkpoints of scripts/train_repa.py with REPA's own model (EMA weights) and the sampler of its
published evaluation command (Euler-Maruyama SDE, guidance only at noise levels up to `guidance_high`). Only the labels are ours (train prevalence: lsgen.methods.gen.ldm.prevalence_labels). The noise is
seeded by the run's seed. Latents are decoded by the SD-VAE and resized to `image_size` (the scored size). Every checkpoint is sampled with each number
of steps in `sampling.ddim_steps` (SDE steps here; the name is shared with the other generators for the summaries). GPU:
    CONFIG=configs/gen_repa_pilot_maskcon_new.yaml sbatch slurm/sample_repa.sh
Output: <out_root>/generation[_<labels>]/<run>/step<step>_ddim<steps>/ with samples.csv + method.json (paths printed to stdout).
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from lsgen.data.labels import suffix
from lsgen.methods.gen.ldm import load_latents, prevalence_labels, runs
from lsgen.utils import REPO_ROOT, git_hash, load_config, setup_logging

log = logging.getLogger("sample_repa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_repa_pilot_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, s, sfx = cfg["repa"], cfg["sampling"], suffix(cfg["labels"], dcfg)
    sys.path.insert(0, str(REPO_ROOT / R["repo"]))
    from models.sit import SiT_models  # noqa: E402  (external/REPA)
    from samplers import euler_maruyama_sampler  # noqa: E402
    torch.set_grad_enabled(False)  # as generate.py: REPA's samplers do not switch gradients off
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ae = load_latents("sd_vae", cfg["autoencoders"]["sd_vae"], cfg["image_size"], None).cuda()
    cond, latent_size = cfg.get("conditioning", {"kind": "coarse"}), R["image_size"] // 8

    for seed, run in runs(cfg, "repa"):
        out_run = Path(cfg["out_root"]) / f"generation{sfx}" / run
        info = json.loads((out_run / "labels.json").read_text())
        pairs, labels = torch.tensor(info["pairs"]), torch.from_numpy(prevalence_labels(info["train_counts"], s["n"], seed))
        requested = pd.DataFrame({"filename": [f"{i:06d}.png" for i in range(s["n"])], "make_id": pairs[labels, 0].numpy()})
        if cond["kind"] != "coarse":
            requested["cluster"], requested["group"] = pairs[labels, 1].numpy(), labels.numpy()
        for ckpt in sorted((out_run / "results" / "checkpoints").glob("*.pt")):
            step = int(ckpt.stem)
            model = SiT_models[R["model"]](input_size=latent_size, num_classes=1000, use_cfg=True, z_dims=[R["enc_dim"]],
                                           encoder_depth=R["encoder_depth"], fused_attn=True, qk_norm=False)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["ema"])
            model = model.cuda().eval()
            for steps in s["ddim_steps"]:
                name = f"step{step:06d}_ddim{steps}"
                out = out_run / name
                out.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(seed)
                t0 = time.time()
                for b in range(0, s["n"], s["batch_size"]):
                    y = labels[b:b + s["batch_size"]].cuda()
                    z = torch.randn(len(y), 4, latent_size, latent_size, device=y.device)
                    x = ae.decode(euler_maruyama_sampler(model, z, y, num_steps=steps, cfg_scale=s["guidance"],
                                                         guidance_high=s["guidance_high"], path_type="linear").float())
                    for i, im in enumerate((x * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()):
                        Image.fromarray(im).save(out / f"{b + i:06d}.png")
                seconds = time.time() - t0
                requested.to_csv(out / "samples.csv", index=False)
                (out / "method.json").write_text(json.dumps({
                    "name": f"{run}_{name}", "generator": f"official REPA {R['model']} ({R['repo']})", "sampler": "euler_maruyama",
                    "uses": cfg["autoencoders"]["sd_vae"]["uses"] + R["uses"] + cond.get("uses", []),
                    "reference_split": s.get("reference_split", "val"), "conditioning": cond, "n_labels": len(pairs), "autoencoder": "sd_vae",
                    "train_image_size": R["image_size"], "step": step, "ddim_steps": steps, "guidance": s["guidance"], "guidance_high": s["guidance_high"],
                    "sampling_seconds": seconds,
                    "git_hash": git_hash(), "seed": seed}, indent=1))
                log.info("%s/%s: %d samples in %.0f s", run, name, s["n"], seconds)
                print(out, flush=True)


if __name__ == "__main__":
    main()
