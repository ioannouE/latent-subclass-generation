"""Step 3 of claude_sprint/SPEC.md: ksub's residual head on frozen DINO features, trained on the pairs that survive augmentation and resampling; pairs
the evidence does not settle are left out of the loss. Coarse labels only; no K is used by the loss (K-hat sets the k-means runs of the evidence). GPU:
    CONFIG=claude_sprint/configs/train.yaml sbatch claude_sprint/slurm/train.sh
Output: <derived_root>/features/claude_<arm>_s<seed>_<size>/{train,val}.csv (+ .json) and results/train/<dataset>/s<seed>/ (val scores).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from common import SPRINT, Data, l2, readout, save
from consensus import coassociation
from gate import class_stats, group_map
from lsgen.eval.clustering import diffusion_fit
from lsgen.features.extract import write_csv
from lsgen.methods.exemplar import train_similarity
from lsgen.methods.repr.ksub.losses import same_class, variance_floor
from lsgen.methods.repr.ksub.model import head
from lsgen.methods.repr.losses import supcon_loss
from lsgen.utils import load_config, provenance, write_json
from score import score
from iterate import step


def evidence(xtr, views, k, seed, runs):
    """Co-association across augmented views and the diffusion partition of one class in one space."""
    pca = PCA(min(50, len(xtr) - 1), random_state=seed).fit(xtr)
    a = coassociation(np.stack([pca.transform(v) for v in views]), k, seed, runs)
    np.fill_diagonal(a, 0)
    return a, diffusion_fit(pca.transform(xtr), k, seed)


def all_evidence(data, views, k, seed, runs, pool):
    """{space: [(A, partition) per class]} in the DINO space and in the space learned on the other classes' clusters."""
    x, coarse, classes = data.f["train"], data.coarse["train"], np.unique(data.coarse["train"])
    pseudo = pool(delayed(readout)(x[coarse == c], x[:1], k[c], seed) for c in classes)
    stats = pool(delayed(class_stats)(x[coarse == c], p[0]) for c, p in zip(classes, pseudo))
    maps = pool(delayed(group_map)([s for i, s in zip(classes, stats) if i != c], 1.0) for c in classes)
    jobs = {"dino": [], "cross": []}
    for c, m in zip(classes, maps):
        a, v = x[coarse == c], views[:, coarse == c]
        mu, m = a.mean(0), m.astype(np.float32)
        jobs["dino"].append(delayed(evidence)(a, v, k[c], seed, runs))
        jobs["cross"].append(delayed(evidence)(l2((a - mu) @ m), np.stack([l2((w - mu) @ m) for w in v]), k[c], seed, runs))
    return {s: pool(j) for s, j in jobs.items()}


def chain_evidence(data, k, seed, rounds, spaces, pool):
    """{space: [(chained similarity, None) per class]} in the DINO space (dino) and after `rounds` rounds of step 5, with the similarity fitted on the
    groups of the other classes (cross) or of every class (all)."""
    classes, ev = np.unique(data.coarse["train"]), {}
    x = [data.f["train"][data.coarse["train"] == c] for c in classes]
    for space in spaces:
        out = pool(delayed(step)(a, a[:1], None, int(n), seed) for a, n in zip(x, k)) if space != "dino" else [(None, a) for a in x]
        for _ in range(rounds if space != "dino" else 0):
            stats = pool(delayed(class_stats)(a, o[0]) for a, o in zip(x, out))
            out = pool(delayed(step)(a, a[:1], stats if space == "all" else stats[:i] + stats[i + 1:], int(n), seed) for i, (a, n) in enumerate(zip(x, k)))
        ev[space] = [(train_similarity(o[1], "chained"), None) for o in out]
    return ev


def targets(a, part, arm, cfg):
    """(weight, candidate) per pair of one class: weight pulls together, candidates enter the softmax; abstained pairs are no candidates."""
    if arm["target"] == "partition":
        w = (part[:, None] == part[None]).astype(np.float32)
        return w, np.ones_like(w, bool)
    if arm["target"] == "soft":
        return a, np.ones_like(a, bool)
    same = a >= cfg["same"]
    return same.astype(np.float32), same | (a <= cfg["different"])


def batch(rows, w, n_classes, per_class, partners, gen):
    """Positions of per_class images from each of n_classes classes: random anchors, each with `partners` images its targets link to it."""
    out = []
    for c in torch.randperm(len(rows), generator=gen, device=gen.device)[:n_classes].tolist():
        anchors = torch.randint(len(rows[c]), (per_class // (partners + 1),), generator=gen, device=gen.device)
        mates = torch.multinomial(w[c][anchors] + 1e-6, partners, generator=gen)
        out.append((c, torch.cat([anchors, mates.flatten()])))
    return out


def fit(f, views, coarse, tg, arm, cfg, seed, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(seed)
    rows = [torch.nonzero(coarse == c).squeeze(1) for c in range(len(tg))]
    w_all, cand_all = [t[0] for t in tg], [t[1] for t in tg]
    net = head(f.shape[1], cfg["hidden"]).to(device)
    opt = torch.optim.AdamW(net.g.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["steps"], pct_start=0.05)
    log = []
    for step in range(cfg["steps"]):
        picks = batch(rows, w_all, cfg["classes_per_batch"], cfg["per_class"], cfg["partners"], gen)
        idx, c = torch.cat([rows[k][p] for k, p in picks]), torch.cat([torch.full_like(p, k) for k, p in picks])
        w, cand = torch.block_diag(*[w_all[k][p[:, None], p] for k, p in picks]), torch.block_diag(*[cand_all[k][p[:, None], p] for k, p in picks]).bool()
        cand = cand & same_class(c) & (idx[:, None] != idx[None])
        w = w * cand
        x = f[idx]
        if arm.get("augment", True):  # half of the images as one of their cached augmented views
            v = torch.randint(len(views), idx.shape, generator=gen, device=device)
            x = torch.where((torch.rand(len(idx), 1, generator=gen, device=device) < .5), views[v, idx].float(), x)
        z, keep = net(x), w.sum(1) > 0
        log_p = (z @ z.T / cfg["tau"]).masked_fill(~cand, float("-inf"))[keep].log_softmax(1).masked_fill(~cand[keep], 0)
        sub = -((w[keep] * log_p).sum(1) / w[keep].sum(1)).mean()
        groups = w.T[:, w.sum(1) ** 2 >= 2 * (w ** 2).sum(1).clamp_min(1e-12)]
        var, cls = variance_floor(z, x, groups), supcon_loss(z, c, cfg["temperature"])
        loss = sub + var + cfg["coarse"] * cls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        log.append([sub.item(), var.item(), cls.item()] if step % 200 == 0 or step == cfg["steps"] - 1 else None)
    print("   sub / var / coarse:", [np.round(t, 3).tolist() for t in log if t][::4], flush=True)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="claude_sprint/configs/train.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg, seed, device = load_config(args.config), args.seed, torch.device("cuda")
    ds = cfg["datasets"][args.dataset]
    cfg |= ds.get("train", {})
    data, images, classes = Data(ds), [], []
    k, views = data.pooled_k(seed), data.views() if "views" in ds else None
    f, coarse = torch.from_numpy(data.f["train"]).to(device), torch.from_numpy(data.coarse["train"]).to(device)
    t0 = time.time()
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        ev = chain_evidence(data, k, seed, cfg["chain_rounds"], {a["space"] for a in cfg["arms"].values()}, pool) if "chain_rounds" in cfg else all_evidence(data, views, k, seed, cfg["runs"], pool)
        print(f"evidence {time.time() - t0:.0f} s", flush=True)
        views = None if views is None else torch.from_numpy(views).half().to(device)
        for name, arm in cfg["arms"].items():
            t0 = time.time()
            tg = [tuple(torch.from_numpy(t).to(device) for t in targets(a, p, arm, cfg)) for a, p in ev[arm["space"]]]
            net = fit(f, views, coarse, tg, arm, cfg, seed, device)
            with torch.no_grad():
                z = {s: net(torch.from_numpy(data.f[s]).to(device)).cpu().numpy() for s in ("train", "val")}
            out = data.derived / "features" / f"claude_{name}_s{seed}_{ds['size']}"
            out.mkdir(parents=True, exist_ok=True)
            for s, a in z.items():
                write_csv(out / f"{s}.csv", [f"{i}.png" for i in data.ids[s]], a)
                write_json(out / f"{s}.json", {**provenance(cfg, seed), "encoder": f"claude_{name}_s{seed}", "arm": arm, "split": s, "n": len(a), "dim": a.shape[1],
                                               "labels": "coarse only; pooled K-hat (label-free)", "conflicting_images": "excluded (load_split)"})
            i, r = score(data, z["train"], z["val"], k, seed, pool)
            images.append(i.assign(arm=name, seed=seed))
            classes.append(r.assign(arm=name, seed=seed))
            print(name, f"{time.time() - t0:.0f} s", i.groupby("coarse")[["map", "p5", "acc_km", "acc_diff"]].mean().mean().round(4).to_dict(), flush=True)
    save(SPRINT / "results" / cfg.get("results", "train") / args.dataset / f"s{seed}", {"images": pd.concat(images), "classes": pd.concat(classes)}, cfg, seed=seed)


if __name__ == "__main__":
    main()
