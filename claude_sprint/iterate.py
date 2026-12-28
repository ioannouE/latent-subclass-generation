"""Step 5 of claude_sprint/SPEC.md: training-free iteration between groups and the similarity learned on the other coarse classes' groups. CPU:
    SCRIPT=iterate CONFIG=claude_sprint/configs/iterate.yaml sbatch claude_sprint/slurm/cpu.sh
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from common import SPRINT, Data, l2, readout, save
from gate import class_stats, group_map
from lsgen.eval.clustering import diffusion_fit
from lsgen.eval.representation import hungarian_correct
from lsgen.eval.retrieval import retrieval_scores
from lsgen.utils import load_config
from score import means_readout


def step(x, xva, stats, k, seed):
    """Groups of one class in the space given by stats (None: as it is), and the space's train / val embeddings."""
    if stats is not None:
        m, mu = group_map(stats, 1.0), x.mean(0)
        x, xva = (l2((a - mu) @ m).astype(np.float32) for a in (x, xva))
    part = diffusion_fit(PCA(min(50, len(x) - 1), random_state=seed).fit_transform(x), k, seed)
    return part, x, xva


def measure(c, part, x, xva, ytr, yva, k, seed):
    cos = xva @ x.T
    km = readout(x, xva, k, seed)
    images = pd.DataFrame({"coarse": c, "image": np.arange(len(xva)), "map": retrieval_scores(cos, cos, yva[:, None] == ytr[None])["ap"],
                           "acc_diff": hungarian_correct(yva, means_readout(x, xva, part)).astype(float), "acc_km": hungarian_correct(yva, km[1]).astype(float)})
    return images, {"coarse": c, "train_diff": hungarian_correct(ytr, part).mean(), "train_km": hungarian_correct(ytr, km[0]).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg, seed = load_config(args.config), args.seed
    data = Data(cfg["datasets"][args.dataset])
    tr, va, classes, k = data.coarse["train"], data.coarse["val"], np.unique(data.coarse["train"]), data.pooled_k(seed)
    ytr, yva = data.fine("train"), data.fine("val")
    clean, avg = data.f["train"], l2(data.f["train"] + data.views().sum(0))
    images, rows = [], []
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        def one(name, x, stats_of):
            out = pool(delayed(step)(x[tr == c], data.f["val"][va == c], stats_of(i), int(k[c]), seed) for i, c in enumerate(classes))
            got = pool(delayed(measure)(c, *o, ytr[tr == c], yva[va == c], int(k[c]), seed) for c, o in zip(classes, out))
            images.append(pd.concat([g[0] for g in got]).assign(arm=name, seed=seed))
            rows.append(pd.DataFrame([g[1] for g in got]).assign(arm=name, seed=seed))
            print(name, images[-1].groupby("coarse")[["map", "acc_diff", "acc_km"]].mean().mean().round(4).to_dict(),
                  rows[-1][["train_diff", "train_km"]].mean().round(4).to_dict(), flush=True)
            return [o[0] for o in out]

        def loo(stats):
            return lambda i: stats[:i] + stats[i + 1:]

        for name, x in (("clean", clean), ("avg", avg)):
            start = one(f"{name}_r0", x, lambda i: None)
            for mode in ("cross", "self") if name == "clean" else ("cross",):
                parts = start
                for r in range(1, cfg["rounds"] + 1):
                    stats = pool(delayed(class_stats)(x[tr == c], p) for c, p in zip(classes, parts))
                    parts = one(f"{name}_{mode}_r{r}", x, loo(stats) if mode == "cross" else lambda i: stats)
        one("clean_oracle", clean, loo(pool(delayed(class_stats)(clean[tr == c], ytr[tr == c]) for c in classes)))
    save(SPRINT / "results/iterate" / args.dataset / f"s{seed}", {"images": pd.concat(images), "classes": pd.concat(rows)}, cfg, seed=seed)


if __name__ == "__main__":
    main()
