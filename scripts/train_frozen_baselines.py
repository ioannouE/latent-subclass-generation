"""FALCON and GEORGE on cached frozen features, ksub's protocol (docs/EXPERIMENT_KSUB.md, "Baselines on frozen DINOv3-L"). The trainable
network is ksub's residual head z = norm(f + g(f)) (lsgen/methods/repr/ksub/model.py, width `hidden`) plus a linear classifier; f is the clean
crop's feature (no augmentation), as in ksub. z is exported for R1-R5.
  FALCON (lsgen/methods/repr/falcon.py): classifier over num_fine fine classes; both of its views are f, its neighbours are drawn from the
    neighbor_pool same-coarse nearest neighbours in f. Its own assignment is the argmax of the fine classifier (uses K).
  GEORGE (scripts/train_george.py): ERM on the coarse label, then per coarse class UMAP + GMM with K by silhouette on the ERM z, then group DRO
    over the (coarse, cluster) groups with a fresh head.
Needs a GPU (minutes): CONFIG=configs/frozen_baselines_cifar100.yaml sbatch slurm/train_frozen_baselines.sh
Output per method and seed: <derived_root>/features/<method>_frozen<tag>_s<seed>_<size>/{train,val,test}.csv (+ .json; GEORGE also
george_erm_frozen...), <derived_root>/repr_models/<run>.pt; FALCON's own assignment in <derived_root>/ksub_clusters/<run>.csv (ksub's format),
GEORGE's clusters in <derived_root>/george_clusters/<run>.csv.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lsgen.data.labels import load_labels, scheme
from lsgen.data.splits import load_split
from lsgen.features.extract import write_csv
from lsgen.methods.repr.common import forward_fp16
from lsgen.methods.repr.falcon import Falcon, coarse_neighbors
from lsgen.methods.repr.ksub.model import head
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, sha256_file, write_json
from train_geosub import load_features
from train_george import LossComputer, george_clusters
from train_repr import lr_factor

log = logging.getLogger("train_frozen_baselines")


def classifier(dim, hidden, n_out, device):
    return torch.nn.Sequential(head(dim, hidden), torch.nn.Linear(dim, n_out)).to(device)


def fit(cfg, net, n, step_loss, seed, device, objective=None):
    """Shuffled mini-batches of row indices; step_loss(idx) -> loss. objective: FALCON's start_epoch / end_step hooks."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = n // cfg["batch_size"]
    total, warmup = cfg["epochs"] * steps, cfg["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, total))
    scaler = torch.amp.GradScaler()
    for epoch in range(cfg["epochs"]):
        if objective:
            objective.start_epoch(epoch + 1)
        perm, losses = torch.randperm(n, generator=gen).to(device), []
        for i in range(steps):
            loss = step_loss(perm[i * cfg["batch_size"]:(i + 1) * cfg["batch_size"]])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if objective:
                objective.end_step(i)
            losses.append(loss.item())
        log.info("epoch %d/%d loss %.4f", epoch + 1, cfg["epochs"], np.mean(losses))
    return float(np.mean(losses))


def train_falcon(cfg, p, f, coarse, n_coarse, seed, device):
    torch.manual_seed(seed)
    net = classifier(f.shape[1], cfg["hidden"], p["num_fine"], device)
    params = {k: v for k, v in p.items() if k not in ("neighbor_pool", "n_neighbors")}
    objective = Falcon(net, num_coarse=n_coarse, device=device, **params)
    pool = torch.from_numpy(coarse_neighbors(f.cpu().numpy(), coarse.cpu().numpy(), p["neighbor_pool"])).to(device)

    def step_loss(idx):
        pick = torch.rand(len(idx), pool.shape[1], device=device).argsort(1)[:, :p["n_neighbors"]]
        return objective.loss((f[idx], f[idx], f[pool[idx].gather(1, pick)], coarse[idx]))
    return {"falcon": net}, fit(cfg, net, len(f), step_loss, seed, device, objective)


def train_george(cfg, p, f, coarse, n_coarse, seed, device):
    torch.manual_seed(seed)
    erm = classifier(f.shape[1], cfg["hidden"], n_coarse, device)
    fit(cfg, erm, len(f), lambda idx: F.cross_entropy(forward_fp16(erm, f[idx]), coarse[idx]), seed, device)
    with torch.no_grad():
        z = erm[0](f).cpu().numpy()
    group, ks = george_clusters(z, coarse.cpu().numpy(), {"george": p}, seed)
    counts = torch.bincount(torch.from_numpy(group)).float()
    dro = LossComputer(torch.nn.CrossEntropyLoss(reduction="none"), True, len(counts), counts, p["robust_lr"],
                       size_adjustments=[p["size_adjustment"]] * len(counts))
    group_t = torch.from_numpy(group).to(device)
    torch.manual_seed(seed)
    gdro = classifier(f.shape[1], cfg["hidden"], n_coarse, device)
    loss = fit(cfg, gdro, len(f), lambda idx: dro(forward_fp16(gdro, f[idx]), coarse[idx], group_t[idx])[0], seed, device)
    return {"george_erm": erm, "george": gdro}, loss, group, ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("training needs a GPU: sbatch slurm/train_frozen_baselines.sh")
    device = torch.device("cuda")
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    coarse_of = load_labels(derived, dcfg["data_root"], cfg["labels"]).make_id  # coarse labels only
    ids = {s: load_split(splits_dir, s, labels=cfg["labels"]) for s in ("train", "val", "test")}
    log.info("images per split after excluding conflicting ones: %s", {s: len(v) for s, v in ids.items()})
    size, tag = cfg["crop"].split("_")[-1], cfg.get("tag", "")
    f = {s: load_features(derived / "features" / f"{cfg['backbone']}_{size}" / f"{s}.csv", ids[s]).to(device) for s in ids}
    coarse = {s: torch.from_numpy(coarse_of[ids[s]].to_numpy()).to(device) for s in ids}
    n_coarse = int(coarse["train"].max()) + 1
    exclude_sha = sha256_file(splits_dir / scheme(cfg["labels"])["exclude"])
    for d in ("features", "repr_models", "ksub_clusters", "george_clusters"):
        (derived / d).mkdir(exist_ok=True)

    for method, p in cfg["methods"].items():
        for seed in cfg["seeds"]:
            log.info("%s, seed %d: %s", method, seed, p)
            extra = {}
            if method == "falcon":
                nets, loss = train_falcon(cfg, p, f["train"], coarse["train"], n_coarse, seed, device)
                own = []
            else:
                nets, loss, group, ks = train_george(cfg, p, f["train"], coarse["train"], n_coarse, seed, device)
                extra = {"k_per_class": ks}
                pd.DataFrame({"id": ids["train"], "make_id": coarse["train"].cpu().numpy(), "cluster": group}).to_csv(
                    derived / "george_clusters" / f"george_frozen{tag}_s{seed}.csv", index=False)
            for name, net in nets.items():
                run = f"{name}_frozen{tag}_s{seed}"
                torch.save(net.state_dict(), derived / "repr_models" / f"{run}.pt")
                out = derived / "features" / f"{run}_{size}"
                out.mkdir(exist_ok=True)
                for split, split_ids in ids.items():
                    with torch.no_grad():
                        z = net[0](f[split])
                        if name == "falcon":
                            own.append(pd.DataFrame({"id": split_ids, "split": split, "make_id": coarse[split].cpu().numpy(),
                                                     "cluster": net[1](z).argmax(1).cpu().numpy()}))
                    write_csv(out / f"{split}.csv", [f"{i}.png" for i in split_ids], z.cpu().numpy())
                    write_json(out / f"{split}.json", {
                        **provenance(cfg, seed, dataset_hash), "encoder": run, "family": "frozen_baseline", "backbone": cfg["backbone"],
                        "method": p, "final_train_loss": loss, "crop": cfg["crop"], "split": split, "n": len(split_ids), "dim": z.shape[1],
                        "labels": f"coarse only ({cfg['labels']} scheme)" + ("; uses K (num_fine)" if name == "falcon" else ""),
                        "exclude_sha256": exclude_sha, **extra})
                    log.info("%s %s: %s", run, split, tuple(z.shape))
                if name == "falcon":
                    pd.concat(own).to_csv(derived / "ksub_clusters" / f"{run}.csv", index=False)


if __name__ == "__main__":
    main()
