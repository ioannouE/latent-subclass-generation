"""Where does RCG lose the coarse class (docs/EXPERIMENT_GENERATION.md, "RCG")? The label enters only through the RDM, so each stage is tested alone,
on val, as macro accuracy over the coarse classes:
  embedding, real val:    a linear probe (cas_predict, fit on the real train embeddings) on the real val embeddings: what MoCo v3 carries
  embedding, RDM step s:  the same probe on embeddings sampled by the RDM against the requested class (the selected checkpoint and the last;
                          one batch of `sampling.rdm_batch_size`, labels balanced)
  image, real val:        the coarse evaluator on the real val images
  image, from real val:   the coarse evaluator on DiT images conditioned on the real val embeddings, one image each
  image, from RDM:        the coarse evaluator on the pilot's own set at the same DiT checkpoint and DDIM steps (G2)
Two processes, because RCG's pinned timm and the evaluator's cannot be loaded together: the first writes the embedding rows and the images, the
second (--score-images) adds the image rows. GPU: sbatch slurm/check_rcg_labels.sh
Output: <reports_root>/generation[_<labels>]/<run>_label_check.{csv,json}; images in <run dir>/from_real_val/.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from lsgen.data.labels import load_labels, suffix
from lsgen.data.splits import load_split
from lsgen.eval.synthesis import cas_predict
from lsgen.methods.gen.ldm import load_latents, runs
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, write_json

log = logging.getLogger("check_rcg_labels")


def row(name, predicted, wanted):
    acc = pd.Series(predicted == wanted).groupby(wanted).mean()
    log.info("%s: %.3f", name, acc.mean())
    return {"what": name, "n": len(wanted), "macro_acc": acc.mean(), **{f"class_{k}": v for k, v in acc.items()}}


def embeddings_and_images(cfg, crops, ids, y, out_run, seed):
    """Probe rows for the real and sampled embeddings; writes one DiT image per real val embedding to <out_run>/from_real_val/."""
    from sample_rcg import sample
    from select_rdm import embed
    from lsgen.methods.gen.rcg import load_rdm, sample_embeddings, setup
    R, s, c = cfg["rcg"], cfg["sampling"], cfg["check"]
    setup(REPO_ROOT / R["repo"], REPO_ROOT / R["libs"], R["encoder"]["arch"])
    from pixel_generator.dit.diffusion import create_diffusion  # (external/rcg)
    from pixel_generator.dit.models import DiT_models
    info, selected = (json.loads((out_run / f).read_text()) for f in ("labels.json", "rdm/selected.json"))
    labels = np.arange(s["rdm_batch_size"]) % len(info["pairs"])  # balanced: the most precise macro accuracy for the number of samples
    last = f"checkpoint-{R['rdm']['steps'] // R['rdm']['ckpt_every'] - 1}.pth"
    rows, x = [], None
    for ckpt, step in ((selected["checkpoint"], selected["step"]), (last, R["rdm"]["steps"])):
        rdm = load_rdm(out_run / "rdm" / "config.yaml", out_run / "rdm" / ckpt)
        if x is None:  # the encoder is frozen: the same for every checkpoint
            x = {split: embed(rdm, [Path(f"{crops}_{R['image_size']}") / f"{i}.png" for i in ids[split]]) for split in ids}
            rows.append(row("embedding, real val", cas_predict(x["train"], y["train"], x["val"]), y["val"]))
        torch.manual_seed(seed)
        z = sample_embeddings(rdm, torch.from_numpy(labels).cuda(), s["rdm_steps"], s["rdm_eta"], s["rdm_batch_size"]).cpu().numpy()
        rows.append(row(f"embedding, RDM step {step}", cas_predict(x["train"], y["train"], z), np.array(info["pairs"])[labels, 0]))
        del rdm

    out, latent_size = out_run / "from_real_val", R["image_size"] // 8
    out.mkdir(exist_ok=True)
    ae = load_latents("sd_vae", cfg["autoencoders"]["sd_vae"], cfg["image_size"], None).cuda()
    model = DiT_models[R["dit"]["model"]](input_size=latent_size, num_classes=1, class_dropout_prob=0, rep_dim=R["encoder"]["dim"])
    ckpt = out_run / "dit" / f"checkpoint-{c['dit_step'] // R['dit']['ckpt_every'] - 1}.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model_ema"])
    model, diffusion = model.cuda().eval(), create_diffusion(str(c["ddim_steps"]))
    torch.manual_seed(seed)
    for b in range(0, len(ids["val"]), c["batch_size"]):
        im = ae.decode(sample(model, diffusion, torch.from_numpy(x["val"][b:b + c["batch_size"]]).cuda(), latent_size, s["guidance"]))
        for i, a in zip(ids["val"][b:], (im * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(a).save(out / f"{i}.png")
    return rows


def score_images(cfg, crops, ids, y, out_run, evaluator):
    """Coarse-evaluator rows for the real val images, the images from their embeddings and the pilot's set."""
    from lsgen.eval.classifier import calibrated_probs, load_classifier
    c, device = cfg["check"], torch.device("cuda")
    model, temperature, transform = load_classifier(evaluator, device)
    pilot = out_run / f"step{c['dit_step']:06d}_ddim{c['ddim_steps']}"
    requested = pd.read_csv(pilot / "samples.csv")
    sets = (("image, real val", [Path(f"{crops}_{cfg['image_size']}") / f"{i}.png" for i in ids["val"]], y["val"]),
            ("image, from real val", [out_run / "from_real_val" / f"{i}.png" for i in ids["val"]], y["val"]),
            ("image, from RDM", [pilot / f for f in requested.filename], requested.make_id.to_numpy()))
    return [row(name, calibrated_probs(model, temperature, files, transform, device).argmax(1), want) for name, files, want in sets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_rcg_pilot_maskcon_new.yaml")
    ap.add_argument("--score-images", action="store_true", help="second process: score the images written by the first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    sfx, derived = suffix(cfg["labels"], dcfg), Path(dcfg["derived_root"])
    (seed, run), = runs(cfg, "rcg")
    out_run, crops = Path(cfg["out_root"]) / f"generation{sfx}" / run, derived / cfg["crop"]
    ids = {split: load_split(Path(dcfg["data_root"]) / "splits", split, labels=cfg["labels"]) for split in ("train", "val")}
    coarse = load_labels(derived, dcfg["data_root"], cfg["labels"]).make_id
    y = {split: coarse.loc[ids[split]].to_numpy() for split in ids}
    csv = Path(dcfg["reports_root"]) / f"generation{sfx}" / f"{run}_label_check.csv"
    if args.score_images:
        rows = score_images(cfg, crops, ids, y, out_run, derived / f"evaluators{sfx}" / "make" / "model.pt")
        table = pd.concat([pd.read_csv(csv), pd.DataFrame(rows)], ignore_index=True)
    else:
        table = pd.DataFrame(embeddings_and_images(cfg, crops, ids, y, out_run, seed))
    table.to_csv(csv, index=False)
    write_json(csv.with_suffix(".json"), {**provenance(cfg, seed), "macro_acc": dict(zip(table.what, table.macro_acc))})
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
