"""Sample use-case-A sets from the RCG runs of scripts/train_rcg.py with RCG's own models and samplers: label -> embedding by the RDM
(checkpoint chosen by scripts/select_rdm.py; its DDIM, `rdm_steps`, `rdm_eta`), embedding -> image by the DiT (EMA weights;
`sampling.sampler`: `ancestral`, RCG's own, or `ddim`, eta = 0 as scripts/sample_dit.py; guidance against its learned null embedding). Labels are in train prevalence
(prevalence_labels). One embedding per sample, drawn once per run, and the same image noise for every set, so sets differ only in the DiT
checkpoint and its steps. Latents are decoded by the SD-VAE and resized to `image_size` (the scored size). GPU:
    CONFIG=configs/gen_rcg_pilot_maskcon_new.yaml sbatch slurm/sample_rcg.sh
Output: <out_root>/generation[_<labels>]/<run>/step<step>_ddim<steps>/ with samples.csv + method.json (paths printed to stdout).
"""
import argparse
import contextlib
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
from lsgen.methods.gen.rcg import load_rdm, sample_embeddings, setup
from lsgen.utils import REPO_ROOT, git_hash, load_config, setup_logging

log = logging.getLogger("sample_rcg")


@torch.no_grad()
def sample(model, diffusion, rep, latent_size, w, sampler="ddim"):
    """Images' latents from embeddings. `ancestral` is RCG's own gen_img (p_sample_loop); w = 1 is no guidance, else [z, z] with [embedding, null
    embedding]. y is unused by an embedding-conditioned RCG DiT."""
    z = torch.randn(len(rep), 4, latent_size, latent_size, device=rep.device)
    fn, kwargs = model.forward, {}
    if w != 1:
        z, rep = torch.cat([z, z]), torch.cat([rep, model.fake_latent.expand_as(rep)])
        fn, kwargs = model.forward_with_cfg, {"cfg_scale": w}
    y = torch.zeros(len(z), dtype=torch.long, device=z.device)
    loop = {"ddim": diffusion.ddim_sample_loop, "ancestral": diffusion.p_sample_loop}[sampler]
    out = loop(fn, z.shape, z, clip_denoised=False, model_kwargs={"y": y, "rep": rep, **kwargs}, device=z.device)
    return out if w == 1 else out.chunk(2)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_rcg_pilot_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, s, sfx = cfg["rcg"], cfg["sampling"], suffix(cfg["labels"], dcfg)
    setup(REPO_ROOT / R["repo"], REPO_ROOT / R["libs"], R["encoder"]["arch"])
    from pixel_generator.dit.diffusion import create_diffusion  # noqa: E402  (external/rcg)
    from pixel_generator.dit.models import DiT_models  # noqa: E402
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ae = load_latents("sd_vae", cfg["autoencoders"]["sd_vae"], cfg["image_size"], None).cuda()
    cond, latent_size = cfg.get("conditioning", {"kind": "coarse"}), R["image_size"] // 8

    for seed, run in runs(cfg, "rcg"):
        out_run = Path(cfg["out_root"]) / f"generation{sfx}" / run
        info, rdm_ckpt = (json.loads((out_run / f).read_text()) for f in ("labels.json", "rdm/selected.json"))
        pairs = torch.tensor(info["pairs"])
        labels = torch.from_numpy(prevalence_labels(info["train_counts"], s["n"], seed))
        requested = pd.DataFrame({"filename": [f"{i:06d}.png" for i in range(s["n"])], "make_id": pairs[labels, 0].numpy()})
        if cond["kind"] != "coarse":
            requested["cluster"], requested["group"] = pairs[labels, 1].numpy(), labels.numpy()
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(sys.stderr):  # RCG prints; stdout is for the set paths only
            rdm = load_rdm(out_run / "rdm" / "config.yaml", out_run / "rdm" / rdm_ckpt["checkpoint"])
            rep = sample_embeddings(rdm, labels.cuda(), s["rdm_steps"], s["rdm_eta"], s["rdm_batch_size"])
        del rdm
        for e in range(R["dit"]["steps"] // R["dit"]["ckpt_every"]):
            step = (e + 1) * R["dit"]["ckpt_every"]
            model = DiT_models[R["dit"]["model"]](input_size=latent_size, num_classes=1, class_dropout_prob=0, rep_dim=R["encoder"]["dim"])
            model.load_state_dict(torch.load(out_run / "dit" / f"checkpoint-{e}.pth", map_location="cpu")["model_ema"])
            model = model.cuda().eval()
            for steps in s["ddim_steps"]:
                name = f"step{step:06d}_ddim{steps}"
                out = out_run / name
                out.mkdir(parents=True, exist_ok=True)
                diffusion = create_diffusion(str(steps))
                torch.manual_seed(seed)
                t0 = time.time()
                for b in range(0, s["n"], s["batch_size"]):
                    x = ae.decode(sample(model, diffusion, rep[b:b + s["batch_size"]], latent_size, s["guidance"], s.get("sampler", "ddim")))
                    for i, im in enumerate((x * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()):
                        Image.fromarray(im).save(out / f"{b + i:06d}.png")
                seconds = time.time() - t0
                requested.to_csv(out / "samples.csv", index=False)
                (out / "method.json").write_text(json.dumps({
                    "name": f"{run}_{name}", "generator": f"official RCG {R['dit']['model']} ({R['repo']})",
                    "uses": cfg["autoencoders"]["sd_vae"]["uses"] + R["encoder"]["uses"] + cond.get("uses", []),
                    "reference_split": s.get("reference_split", "val"), "conditioning": cond, "n_labels": len(pairs), "autoencoder": "sd_vae",
                    "train_image_size": R["image_size"], "step": step, "rdm_step": rdm_ckpt["step"], "sampler": s.get("sampler", "ddim"), "ddim_steps": steps, "guidance": s["guidance"],
                    "sampling_seconds": seconds, "git_hash": git_hash(), "seed": seed}, indent=1))
                log.info("%s/%s: %d samples in %.0f s", run, name, s["n"], seconds)
                print(out, flush=True)


if __name__ == "__main__":
    main()
