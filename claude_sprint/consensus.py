"""Step 2 of claude_sprint/SPEC.md: groupings of the train images by agreement across augmented views and resamples, against k-means and diffusion maps,
all with the same label-free K-hat. One seed per call; fine labels only score. CPU:
    sbatch claude_sprint/slurm/consensus.sh        # and `python claude_sprint/consensus.py --config ... --collect` afterwards
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from common import SPRINT, Data, l2, macro, paired_bootstrap, readout, save
from gate import class_stats, group_map
from lsgen.eval.clustering import diffusion_fit, graph_diffusion_fit
from lsgen.eval.representation import hungarian_correct
from lsgen.utils import load_config


def coassociation(views, k, seed, runs=60, share=0.8):
    """(N, N) share of k-means runs that put i and j together, among the runs that hold both. views (V, N, d): each run draws one view, a random
    `share` of the images and a number of clusters in [k, 2k]."""
    rng, n = np.random.default_rng(seed), views.shape[1]
    together, both = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for r in range(runs):
        rows = np.sort(rng.choice(n, int(share * n), replace=False))
        labels = KMeans(int(rng.integers(k, 2 * k + 1)), n_init=1, random_state=seed * 1000 + r).fit_predict(views[rng.integers(len(views)), rows])
        one = np.zeros((n, labels.max() + 1), np.float32)
        one[rows, labels] = 1
        there = one.sum(1)
        together += one @ one.T
        both += np.outer(there, there)
    return together / np.maximum(both, 1)


def pair_quality(same, different, fine):
    """Precision of the pairs called same / different, and the share of the true same-subclass pairs that are called same."""
    i, j = np.triu_indices(len(fine), 1)
    truth, s, d = (fine[i] == fine[j]), same[i, j], different[i, j]
    return {"same_precision": truth[s].mean(), "same_recall": s[truth].mean(), "diff_precision": 1 - truth[d].mean()}


def run_class(c, xtr, xva, views, k, seed, runs, ytr, yva, space):
    """Every grouping of one class in one space; xtr, xva, views are L2-normalised."""
    pca = PCA(min(50, len(xtr) - 1), random_state=seed).fit(xtr)
    z, zv = pca.transform(xtr), np.stack([pca.transform(v) for v in views])
    parts, pairs = {"kmeans": readout(xtr, xva, k, seed)[0], "diffusion": diffusion_fit(z, k, seed)}, {}
    for name, v in (("cons_clean", z[None]), ("cons_views", zv)):
        a = coassociation(v, k, seed, runs)
        np.fill_diagonal(a, 0)
        parts[name] = graph_diffusion_fit(csr_matrix(a + 1e-6), k, seed)
        pairs[name] = pair_quality(a >= 0.9, a == 0, ytr)
    images, rows = [], []
    for name, p in parts.items():
        mu = l2(np.stack([xtr[p == g].mean(0) for g in np.unique(p)]))
        images.append(pd.DataFrame({"arm": f"{space}/{name}", "coarse": c, "image": np.arange(len(xva)),
                                    "acc": hungarian_correct(yva, (xva @ mu.T).argmax(1)).astype(float)}))
        same = p[:, None] == p[None]
        rows.append({"arm": f"{space}/{name}", "coarse": c, "acc_train": hungarian_correct(ytr, p).mean(),
                     **pairs.get(name, pair_quality(same, ~same, ytr))})
    return pd.concat(images), pd.DataFrame(rows)


def run(cfg, name, seed):
    data, n_jobs = Data(cfg["datasets"][name]), int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    x, coarse, classes, k = data.f["train"], data.coarse["train"], np.unique(data.coarse["train"]), data.pooled_k(seed)
    ytr, yva, views, pseudo = data.fine("train"), data.fine("val"), data.views(), np.zeros(len(x), int)
    for c, p in zip(classes, Parallel(n_jobs=n_jobs)(delayed(readout)(x[coarse == c], x[:1], k[c], seed) for c in classes)):
        pseudo[coarse == c] = p[0]
    stats = Parallel(n_jobs=n_jobs)(delayed(class_stats)(x[coarse == c], pseudo[coarse == c]) for c in classes)
    maps = Parallel(n_jobs=n_jobs)(delayed(group_map)([s for i, s in zip(classes, stats) if i != c], 1.0) for c in classes)
    print("maps", flush=True)
    jobs = []
    for c, m in zip(classes, maps):
        tr, va = coarse == c, data.coarse["val"] == c
        a, b, v = x[tr], data.f["val"][va], views[:, tr]
        mu, m = a.mean(0), m.astype(np.float32)
        jobs += [delayed(run_class)(c, a, b, v, k[c], seed, cfg["runs"], ytr[tr], yva[va], "dino"),
                 delayed(run_class)(c, l2((a - mu) @ m), l2((b - mu) @ m), np.stack([l2((w - mu) @ m) for w in v]), k[c], seed, cfg["runs"], ytr[tr], yva[va], "cross")]
    images, rows = zip(*Parallel(n_jobs=n_jobs)(jobs))
    save(SPRINT / "results/consensus" / name / f"s{seed}", {"images": pd.concat(images), "groups": pd.concat(rows)}, cfg, seed=seed)


def collect(cfg):
    for name in cfg["datasets"]:
        out = SPRINT / "results/consensus" / name
        if not list(out.glob("s*/groups.csv")):
            continue
        images, rows = (pd.concat([pd.read_csv(p) for p in sorted(out.glob(f"s*/{t}.csv"))]) for t in ("images", "groups"))
        images = images.groupby(["arm", "coarse", "image"], sort=False).acc.mean().reset_index()
        ref, table = images[images.arm == "dino/kmeans"], []
        for arm, t in images.groupby("arm", sort=False):
            d, lo, hi = paired_bootstrap(t.acc, ref.acc, ref.coarse.to_numpy())
            r = rows[rows.arm == arm]
            cols = ["acc_train", "same_precision", "same_recall", "diff_precision"]
            table.append({"arm": arm, "acc_val": macro(t, ["acc"]).acc, "gain": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", **macro(r, cols)})
        table = pd.DataFrame(table).round(4)
        table.to_csv(out / "summary.csv", index=False)
        print(name, len(list(out.glob("s*/groups.csv"))), "seeds\n" + table.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="claude_sprint/configs/consensus.yaml")
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    config = load_config(args.config)
    collect(config) if args.collect else run(config, args.dataset, args.seed)
