"""Exemplar ksub (docs/EXPERIMENT_EXEMPLAR.md, M2): ksub's residual head z = norm(f + g(f)) on cached frozen features f, trained with ksub's losses
but with a fixed similarity between images of one coarse class as pair weights (lsgen/methods/exemplar.py) instead of prototypes.
Coarse labels only, no K. Needs a GPU:
    CONFIG=configs/exemplar_maskcon_new.yaml sbatch slurm/train_exemplar.sh
Output per method and seed (run = exemplar_<method><tag>_s<seed>): <derived_root>/features/<run>_<size>/{train,val,test}.csv (+ .json) = z, scored by
scripts/eval_representation.py, and <derived_root>/repr_models/<run>.pt.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from lsgen.data.labels import coarse_classes, load_labels, scheme
from lsgen.data.splits import load_split
from lsgen.eval.representation import knn_accuracy
from lsgen.features.extract import write_csv
from lsgen.methods.exemplar import train_similarity
from lsgen.methods.repr.ksub.losses import batch_weights, exemplar_loss
from lsgen.methods.repr.ksub.model import head
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, sha256_file, write_json
from train_geosub import load_features
from train_ksub import class_batch
from train_repr import lr_factor

log = logging.getLogger("train_exemplar")


def train(cfg, weights, seed, f, coarse, sims, device, val):
    """Head trained on train features f (N, D), coarse (N,) and the per-class similarities. val = (features, coarse) for monitoring only."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = head(f.shape[1], cfg["hidden"]).to(device)
    rows_of = [torch.nonzero(coarse == c).squeeze(1) for c in range(len(sims))]
    position = torch.empty_like(coarse)
    for rows in rows_of:
        position[rows] = torch.arange(len(rows))
    f, coarse, position, sims = f.to(device), coarse.to(device), position.to(device), [s.to(device) for s in sims]
    opt = torch.optim.AdamW(net.g.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(coarse) // (cfg["classes_per_batch"] * cfg["per_class"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg["warmup_epochs"] * steps, cfg["epochs"] * steps))
    for epoch in range(cfg["epochs"]):
        logs = []
        for _ in range(steps):
            idx = class_batch(rows_of, cfg["classes_per_batch"], cfg["per_class"], gen).to(device)
            w = batch_weights(sims, position, coarse, idx)
            loss, terms = exemplar_loss(net(f[idx]), f[idx], coarse[idx], w, weights, cfg["tau"], cfg["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            logs.append({"loss": loss.item(), **{k: v.item() for k, v in terms.items()}})
        msg = f"epoch {epoch + 1}/{cfg['epochs']} " + " ".join(f"{k} {np.mean([t[k] for t in logs]):.4f}" for k in logs[0])
        if (epoch + 1) % cfg["eval_every"] == 0:
            with torch.no_grad():
                xtr, xva = net(f).cpu().numpy(), net(val[0].to(device)).cpu().numpy()
            msg += f" | val kNN@20 coarse acc {knn_accuracy(xtr, coarse.cpu().numpy(), xva, val[1].numpy()):.4f}"
        log.info(msg)
    return net.eval(), float(np.mean([t["loss"] for t in logs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exemplar_maskcon_new.yaml")
    ap.add_argument("--methods", nargs="*", help="subset of the methods in the config (default: all)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("training needs a GPU: sbatch slurm/train_exemplar.sh")
    device = torch.device("cuda")
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    coarse_of = load_labels(derived, dcfg["data_root"], cfg["labels"]).make_id  # coarse labels only
    n_coarse = len(coarse_classes(dcfg["data_root"], cfg["labels"]))
    ids = {s: load_split(splits_dir, s, labels=cfg["labels"]) for s in ("train", "val", "test")}
    log.info("images per split after excluding conflicting ones: %s", {s: len(v) for s, v in ids.items()})
    exclude_sha = sha256_file(splits_dir / scheme(cfg["labels"])["exclude"])

    size = cfg["crop"].split("_")[-1]
    feats = {s: load_features(derived / "features" / f"{cfg['backbone']}_{size}" / f"{s}.csv", ids[s]) for s in ids}
    coarse = {s: torch.from_numpy(coarse_of[ids[s]].to_numpy()) for s in ids}
    for method, weights in cfg["methods"].items():
        if args.methods and method not in args.methods:
            continue
        x, steps = feats["train"].numpy(), weights.get("walk", 8) + 1  # the walk starts at the image itself: one step more than the gate's t
        sims = [torch.from_numpy(train_similarity(x[coarse["train"].numpy() == c], weights["similarity"], steps=steps)) for c in range(n_coarse)]
        for seed in cfg["seeds"]:
            run = f"exemplar_{method}{cfg['tag']}_s{seed}"
            log.info("%s: %s, seed %d", run, weights, seed)
            net, final_loss = train(cfg, weights, seed, feats["train"], coarse["train"], sims, device, (feats["val"], coarse["val"]))
            (derived / "repr_models").mkdir(exist_ok=True)
            torch.save({"head": net.state_dict()}, derived / "repr_models" / f"{run}.pt")
            out = derived / "features" / f"{run}_{size}"
            out.mkdir(parents=True, exist_ok=True)
            for split, split_ids in ids.items():
                with torch.no_grad():
                    z = net(feats[split].to(device)).cpu().numpy()
                write_csv(out / f"{split}.csv", [f"{i}.png" for i in split_ids], z)
                write_json(out / f"{split}.json", {
                    **provenance(cfg, seed, dataset_hash), "encoder": run, "family": "exemplar", "backbone": cfg["backbone"], "method": weights,
                    "final_train_loss": final_loss, "crop": cfg["crop"], "split": split, "n": len(split_ids), "dim": z.shape[1],
                    "labels": f"coarse ({cfg['labels']} scheme), no K", "exclude_sha256": exclude_sha})


if __name__ == "__main__":
    main()
