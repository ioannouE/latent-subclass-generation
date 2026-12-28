"""Controlled validation pilot. Blend the tree and prototype pair distributions."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize

from common import ROOT, settings, inputs, record
from evaluate import evaluate_pair
from lsgen.methods.repr.ksub.losses import pair_loss, pair_weights, same_class, var_loss
from lsgen.methods.repr.ksub.model import head, soft_assign, init_prototypes, ema_update, oversplit_k
from lsgen.methods.repr.losses import supcon_loss
from lsgen.utils import load_config
from predict import concatenate
from train_ksub import class_batch, lr_factor


def consensus_weights(r, c, codes, mix):
    """The two pair distributions have equal row mass when both have support."""
    soft = pair_weights(r, c)
    if not mix:
        return soft
    agreement = (codes[:, None] == codes[None, :]).float().mean(2) * same_class(c)
    return (1-mix)*normalize(soft, p=1, dim=1) + mix*normalize(agreement, p=1, dim=1)


def fit(cfg, f, y, k, codes, seed, mix, epochs):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    weights = cfg["methods"]["a2f"]
    mu = init_prototypes(f, y, k.tolist(), seed)
    model = head(f.shape[1], cfg["hidden"])
    rows = [torch.where(y == c)[0] for c in range(len(k))]
    steps = len(y) // (cfg["classes_per_batch"] * cfg["per_class"])
    opt = torch.optim.AdamW(model.g.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg["warmup_epochs"]*steps, epochs*steps))
    history = []
    for epoch in range(epochs):
        start = time.time()
        losses = []
        for _ in range(steps):
            i = class_batch(rows, cfg["classes_per_batch"], cfg["per_class"], gen)
            z, c = model(f[i]), y[i]
            r = soft_assign(z.detach(), c, mu, k, cfg["tau_a"])
            w = consensus_weights(r, c, codes[i], mix)
            loss = (weights["coarse"] * supcon_loss(z, c, cfg["temperature"])
                    + weights["sub"] * pair_loss(z, c, w, cfg["tau"])
                    + weights["var"] * var_loss(z, f[i], c, r))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            ema_update(mu, z.detach(), c, r, cfg["momentum"])
            losses.append(loss.item())
        if cfg.get("recluster_every") and (epoch+1) % cfg["recluster_every"] == 0:
            with torch.no_grad():
                mu = init_prototypes(model(f), y, k.tolist(), seed)
        history.append(float(np.mean(losses)))
        print("epoch", epoch+1, history[-1], "seconds", round(time.time()-start, 1))
        assert np.isfinite(history[-1])
    return model.eval(), history


def run(index):
    task = index % 2
    params = load_config(ROOT / "configs/short.yaml")
    arm = params["arms"][index//2]
    cfg, seed, _, recipe, data, out = settings(task)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    torch.set_num_threads(workers)
    (tr, x, y), (val, q, v) = [inputs(data, recipe, s) for s in ("train", "val")]
    est = json.loads((out / "estimate.json").read_text())
    with np.load(out / "trees.npz") as tree:
        assert np.array_equal(tr, tree["ids"]) and np.array_equal(tree["y"], y)
        codes = torch.from_numpy(tree["cuts"])
    initial = est["pooled" if arm == "pooled" else "counts"]
    target = torch.from_numpy(y)
    k = oversplit_k(torch.tensor(initial), recipe["methods"]["a2f"]["k_over"], torch.bincount(target))
    counts = dict(enumerate(est["counts"]))
    print(recipe["labels"], arm, k.tolist(), "assignment", list(counts.values()))
    mix = params["mix"] if arm == "consensus" else 0
    net, losses = fit(recipe, torch.from_numpy(x), target, k, codes, seed, mix, params["epochs"])
    save = out / f"short_{arm}"
    save.mkdir(exist_ok=True)
    torch.save(dict(head=net.state_dict(), k_train=k, seed=seed), save / "head.pt")
    with torch.no_grad():
        pair = tuple(torch.cat([net(b) for b in torch.from_numpy(a).split(2048)]).numpy() for a in (x, q))
    torch.set_num_threads(1)
    results = []
    for name, bank in [("head", pair), ("concat", concatenate((x, q), pair))]:
        r, a = evaluate_pair(data, recipe["labels"], (tr, val), y, v, bank, counts, seed, workers,
                             cfg["readout"], save / f"{name}_centers.npz")
        print(name, r[["acc", "ap", "coverage", "coarse", "ari"]].mean().to_dict())
        results.append(r.assign(method=name, arm=arm, seed=seed))
        a.to_csv(save / f"{name}.csv.gz", index=False)
    pd.concat(results).to_csv(save / "scores.csv", index=False)
    record(task, save.name, split="val", params=params, arm=arm, mix=mix, k_train=k.tolist(), losses=losses)


if __name__ == "__main__":
    run(int(sys.argv[1]))
