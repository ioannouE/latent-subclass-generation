"""Where does RCG lose the coarse class (docs/EXPERIMENT_GENERATION.md, "RCG")? The label enters only through the RDM, so each stage is tested alone,
on val, as macro accuracy over the coarse classes:
  embedding, real val:    a linear probe (cas_predict, fit on the real train embeddings) on the real val embeddings: what MoCo v3 carries
  embedding, RDM step s:  the same probe on embeddings sampled by the RDM against the requested class (the selected checkpoint and the last;
                          one batch of `sampling.rdm_batch_size`, labels balanced)
  image, real val:        the coarse evaluator on the real val images
  image, from real val:   the coarse evaluator on DiT images conditioned on the real val embeddings, one image each
  image, from RDM:        the coarse evaluator on the pilot's own set at the same DiT checkpoint and DDIM steps (G2)
GPU: sbatch slurm/check_rcg_labels.sh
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
from sample_rcg import sample
from select_rdm import embed

from lsgen.data.labels import load_labels, suffix
from lsgen.data.splits import load_split
from lsgen.eval.classifier import calibrated_probs, load_classifier
from lsgen.eval.synthesis import cas_predict
from lsgen.methods.gen.ldm import load_latents, runs
from lsgen.methods.gen.rcg import load_rdm, sample_embeddings, setup
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, write_json

log = logging.getLogger("check_rcg_labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_rcg_pilot_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, s, c, sfx, derived = cfg["rcg"], cfg["sampling"], cfg["check"], suffix(cfg["labels"], dcfg), Path(dcfg["derived_root"])
    setup(REPO_ROOT / R["repo"], REPO_ROOT / R["libs"])
    from pixel_generator.dit.diffusion import create_diffusion  # noqa: E402  (external/rcg)
    from pixel_generator.dit.models import DiT_models  # noqa: E402
    (seed, run), = runs(cfg, "rcg")
    out_run = Path(cfg["out_root"]) / f"generation{sfx}" / run
    ids = {split: load_split(Path(dcfg["data_root"]) / "splits", split, labels=cfg["labels"]) for split in ("train", "val")}
    coarse = load_labels(derived, dcfg["data_root"], cfg["labels"]).make_id
    y = {split: coarse.loc[ids[split]].to_numpy() for split in ids}
    rows = []

    def add(name, predicted, wanted):
        acc = pd.Series(predicted == wanted).groupby(wanted).mean()
        rows.append({"what": name, "n": len(wanted), "macro_acc": acc.mean(), **{f"class_{k}": v for k, v in acc.items()}})
        log.info("%s: %.3f", name, acc.mean())

    # embeddings
    info, selected = (json.loads((out_run / f).read_text()) for f in ("labels.json", "rdm/selected.json"))
    labels = np.arange(s["rdm_batch_size"]) % len(info["pairs"])  # balanced: the most precise macro accuracy for the number of samples
    last = f"checkpoint-{R['rdm']['steps'] // R['rdm']['ckpt_every'] - 1}.pth"
    x = None
    for ckpt, step in ((selected["checkpoint"], selected["step"]), (last, R["rdm"]["steps"])):
        rdm = load_rdm(out_run / "rdm" / "config.yaml", out_run / "rdm" / ckpt)
        if x is None:  # the encoder is frozen: the same for every checkpoint
            x = {split: embed(rdm, [derived / f"{cfg['crop']}_{R['image_size']}" / f"{i}.png" for i in ids[split]]) for split in ids}
            add("embedding, real val", cas_predict(x["train"], y["train"], x["val"]), y["val"])
        torch.manual_seed(seed)
        z = sample_embeddings(rdm, torch.from_numpy(labels).cuda(), s["rdm_steps"], s["rdm_eta"], s["rdm_batch_size"]).cpu().numpy()
        add(f"embedding, RDM step {step}", cas_predict(x["train"], y["train"], z), np.array(info["pairs"])[labels, 0])
        del rdm

    # images from the real val embeddings, by the DiT alone
    out = out_run / "from_real_val"
    out.mkdir(exist_ok=True)
    ae = load_latents("sd_vae", cfg["autoencoders"]["sd_vae"], cfg["image_size"], None).cuda()
    model = DiT_models[R["dit"]["model"]](input_size=R["image_size"] // 8, num_classes=1, class_dropout_prob=0, rep_dim=R["encoder"]["dim"])
    ckpt = out_run / "dit" / f"checkpoint-{c['dit_step'] // R['dit']['ckpt_every'] - 1}.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model_ema"])
    model, diffusion = model.cuda().eval(), create_diffusion(str(c["ddim_steps"]))
    rep = x["val"]
    torch.manual_seed(seed)
    paths = [out / f"{i:06d}.png" for i in range(len(rep))]
    for b in range(0, len(rep), s["batch_size"]):
        im = ae.decode(sample(model, diffusion, torch.from_numpy(rep[b:b + s["batch_size"]]).cuda(), R["image_size"] // 8, s["guidance"]))
        for path, a in zip(paths[b:], (im * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(a).save(path)

    # the coarse evaluator on images
    device = torch.device("cuda")
    evaluator, temperature, transform = load_classifier(derived / f"evaluators{sfx}" / "make" / "model.pt", device)
    pilot = out_run / f"step{c['dit_step']:06d}_ddim{c['ddim_steps']}"
    requested = pd.read_csv(pilot / "samples.csv")
    for name, files, want in (("image, real val", [derived / f"{cfg['crop']}_{cfg['image_size']}" / f"{i}.png" for i in ids["val"]], y["val"]),
                              ("image, from real val", paths, y["val"]),
                              ("image, from RDM", [pilot / f for f in requested.filename], requested.make_id.to_numpy())):
        add(name, calibrated_probs(evaluator, temperature, files, transform, device).argmax(1), want)

    table = pd.DataFrame(rows)
    reports = Path(dcfg["reports_root"]) / f"generation{sfx}"
    table.to_csv(reports / f"{run}_label_check.csv", index=False)
    write_json(reports / f"{run}_label_check.json", {**provenance(cfg, seed), "macro_acc": dict(zip(table.what, table.macro_acc))})
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
