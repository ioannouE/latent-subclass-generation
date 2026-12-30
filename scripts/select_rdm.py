"""Choose RCG's RDM checkpoint (scripts/train_rcg.py) on val, in the space of the embeddings it generates, before any image is sampled. Per
checkpoint: KID between embeddings sampled with train-prevalence labels and the val embeddings, and the copy rate: the share of samples closer
(cosine) to a train embedding (images and their flips) than 95% of the val images are, so real val scores 0.05. The checkpoint is chosen by
the G-0c rule 2 (lsgen.methods.gen.rcg.choose_budget). GPU, inside slurm/sample_rcg.sh.
Output: <reports_root>/generation[_<labels>]/<run>_rdm.{csv,json} and <run dir>/rdm/selected.json (read by scripts/sample_rcg.py).
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from lsgen.data.labels import suffix
from lsgen.data.splits import load_split
from lsgen.eval.memorization import nearest_similarity
from lsgen.eval.synthesis import kid
from lsgen.methods.gen.ldm import prevalence_labels, runs
from lsgen.methods.gen.rcg import choose_budget, load_rdm, sample_embeddings, setup
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, write_json

log = logging.getLogger("select_rdm")


@torch.no_grad()
def embed(rdm, paths, flip=False, batch_size=256):
    """Embeddings of real images through the RDM's own input pipeline (frozen encoder, per-image standardisation)."""
    out = []
    for b in range(0, len(paths), batch_size):
        x = np.stack([np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC)) for p in paths[b:b + batch_size]])  # as RCG's transforms
        x = torch.from_numpy(x).permute(0, 3, 1, 2).cuda().float() / 255
        x = x.flip(-1) if flip else x
        z, _ = rdm.get_input({"image": x.permute(0, 2, 3, 1), "class_label": None}, "image")
        out.append(z.flatten(1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gen_rcg_pilot_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    R, s, sfx = cfg["rcg"], cfg["sampling"], suffix(cfg["labels"], dcfg)
    setup(REPO_ROOT / R["repo"], REPO_ROOT / R["libs"], R["encoder"]["arch"])
    images = Path(dcfg["derived_root"]) / f"{cfg['crop']}_{cfg.get('source_size', R['image_size'])}"
    paths = {split: [images / f"{i}.png" for i in load_split(Path(dcfg["data_root"]) / "splits", split, labels=cfg["labels"])] for split in ("train", "val")}

    for seed, run in runs(cfg, "rcg"):
        out = Path(cfg["out_root"]) / f"generation{sfx}" / run
        labels = torch.from_numpy(prevalence_labels(json.loads((out / "labels.json").read_text())["train_counts"], s["n"], seed)).cuda()
        ckpts = [out / "rdm" / f"checkpoint-{e}.pth" for e in range(R["rdm"]["steps"] // R["rdm"]["ckpt_every"])]
        rows, train = [], None
        for e, ckpt in enumerate(ckpts):
            rdm = load_rdm(out / "rdm" / "config.yaml", ckpt)
            if train is None:  # the encoder is frozen: the same for every checkpoint
                train, val = np.concatenate([embed(rdm, paths["train"], flip) for flip in (False, True)]), embed(rdm, paths["val"])
                threshold = np.quantile(nearest_similarity(val, train)[0], 0.95)
            torch.manual_seed(seed)
            z = sample_embeddings(rdm, labels, s["rdm_steps"], s["rdm_eta"], s["rdm_batch_size"]).cpu().numpy()
            rows.append({"step": (e + 1) * R["rdm"]["ckpt_every"], "kid": kid(z, val), "copies": (nearest_similarity(z, train)[0] > threshold).mean()})
            log.info("%s: %s", run, rows[-1])
        table = pd.DataFrame(rows)
        best = choose_budget(table.kid.tolist(), table.copies.tolist(), max_copies=0.05 + 0.05)
        selected = {"checkpoint": ckpts[best].name, **rows[best], "copy_threshold": threshold, "kid_train_val": kid(train, val)}
        reports = Path(dcfg["reports_root"]) / f"generation{sfx}"
        table.to_csv(reports / f"{run}_rdm.csv", index=False)
        write_json(reports / f"{run}_rdm.json", {**provenance(cfg, seed), "selected": selected})
        write_json(out / "rdm" / "selected.json", selected)
        log.info("%s: selected %s", run, selected)


if __name__ == "__main__":
    main()
