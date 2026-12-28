"""Step 1 of claude_sprint/SPEC.md: does a linear similarity learned on the OTHER coarse classes separate a class's subclasses better than DINO cosine?
Val only; fine labels score, and define the groups of the *_oracle arms (diagnostics). CPU:
    CONFIG=claude_sprint/configs/gate.yaml SCRIPT=gate sbatch claude_sprint/slurm/cpu.sh   # one task per dataset and seed; then --collect
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import SPRINT, Data, class_scores, l2, macro, paired_bootstrap, readout, save
from lsgen.utils import load_config


def class_stats(x, group):
    """One coarse class: sums of the within- and between-group scatter, their degrees of freedom and image count. Groups of one image are dropped."""
    g = np.unique(group, return_inverse=True)[1]
    keep = np.bincount(g)[g] > 1
    x, g = x[keep].astype(np.float64), np.unique(g[keep], return_inverse=True)[1]
    n = np.bincount(g)
    mean = np.zeros((len(n), x.shape[1]))
    np.add.at(mean, g, x)
    mean /= n[:, None]
    r, m = x - mean[g], mean - x.mean(0)
    return r.T @ r, (m * n[:, None]).T @ m, len(x) - len(n), len(x)


def plda(s_w, s_b, ridge):
    """(D, D) map to the posterior mean of the group variable: whiten by S_w + ridge, then shrink each direction by b / (b + 1), b = its between-group
    variance in units of the within-group one. s_b None: whitening only."""
    lam, u = np.linalg.eigh(s_w)
    w = u / np.sqrt(lam.clip(0) + ridge * lam.mean())
    if s_b is None:
        return w @ u.T
    b, v = np.linalg.eigh(w.T @ s_b @ w)
    b = b.clip(0)
    return w @ v * (b / (b + 1))


def group_map(stats, ridge):
    """PLDA map from the class_stats of one or more coarse classes."""
    w, b, dof, n = (sum(t) for t in zip(*stats))
    return plda(w / dof, b / n, ridge)


def run_arm(c, arm, m, data, seed, k_hat, k_true, fine):
    """Val scores of one class under one arm; m = (function, arguments) of its map, computed here so that arms run in parallel."""
    tr, va = data.coarse["train"] == c, data.coarse["val"] == c
    xtr, xva = data.f["train"][tr], data.f["val"][va]
    if arm != "dino":
        m, mu = m[0](*m[1:]), 0 if arm.startswith("views") else xtr.mean(0)
        xtr, xva = (l2((x - mu) @ m).astype(np.float32) for x in (xtr, xva))
    s = class_scores(xtr, xva, fine["train"][tr], fine["val"][va], k_hat, k_true, seed)
    return s.assign(arm=arm, seed=seed, coarse=c, image=np.flatnonzero(va))


def run(cfg, name, seed):
    data, n_jobs = Data(cfg["datasets"][name]), int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    x, coarse, classes = data.f["train"], data.coarse["train"], np.unique(data.coarse["train"])
    fine, k_hat, k_true = {s: data.fine(s) for s in ("train", "val")}, data.pooled_k(seed), data.true_k()
    v = data.views()
    mean = v.mean(0)
    s_views = sum(Parallel(n_jobs=n_jobs)(delayed(lambda r: r.T @ r)((a - mean).astype(np.float64)) for a in v)) / (len(v) - 1) / v.shape[1]
    del v
    with Parallel(n_jobs=n_jobs) as pool:
        rows = {c: np.flatnonzero(coarse == c) for c in classes}
        pseudo = pool(delayed(readout)(x[rows[c]], x[:1], k_hat[c], seed) for c in classes)
        stats = {"oracle": pool(delayed(class_stats)(x[rows[c]], fine["train"][rows[c]]) for c in classes),
                 "pseudo": pool(delayed(class_stats)(x[rows[c]], p[0]) for c, p in zip(classes, pseudo))}
        jobs = []
        for c in classes:
            maps = {"dino": None}
            for r in cfg["ridges"]:
                maps[f"views_r{r}"] = (plda, s_views, None, r)
                for g, s in stats.items():
                    maps |= {f"cross_{g}_r{r}": (group_map, [t for i, t in zip(classes, s) if i != c], r), f"self_{g}_r{r}": (group_map, [s[c]], r)}
            jobs += [(c, arm, m) for arm, m in maps.items()]
        per = pd.concat(pool(delayed(run_arm)(c, arm, m, data, seed, k_hat[c], k_true[c], fine) for c, arm, m in jobs))
    save(SPRINT / "results/gate" / name / f"s{seed}", {"images": per}, cfg, seed=seed)


def collect(cfg, name):
    out, cols = SPRINT / "results/gate" / name, ["map", "p5", "acc", "acc_true_k"]
    per = pd.concat([pd.read_csv(p) for p in sorted(out.glob("s*/images.csv"))])
    images = per.groupby(["arm", "coarse", "image"], sort=False)[cols].mean().reset_index()  # seeds averaged
    ref = images[images.arm == "dino"].sort_values("image")
    table = []
    for arm, t in images.groupby("arm", sort=False):
        t = t.sort_values("image")
        row = {"arm": arm, **macro(t, cols).round(4)}
        for col in cols:
            d, lo, hi = paired_bootstrap(t[col], ref[col], ref.coarse.to_numpy())
            row[f"d_{col}"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(out / "summary.csv", index=False)
    images.groupby(["arm", "coarse"])[cols].mean().reset_index().to_csv(out / "per_class.csv", index=False)
    print(name, per.seed.nunique(), "seeds\n" + table.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="claude_sprint/configs/gate.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    config = load_config(args.config)
    collect(config, args.dataset) if args.collect else run(config, args.dataset, args.seed)
