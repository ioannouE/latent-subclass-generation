"""Step 8 of claude_sprint/SPEC.md: label-free transfer score of the similarity learned on the other coarse classes. The true gain (fine labels, scoring only)
is printed next to it. CPU:
    SCRIPT=transfer CONFIG=claude_sprint/configs/consensus.yaml sbatch claude_sprint/slurm/cpu.sh
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import SPRINT, Data, save
from gate import class_stats
from iterate import step
from lsgen.eval.retrieval import retrieval_scores
from lsgen.utils import load_config


def self_map(x, y, n_query=2500):
    """mAP of retrieving the images of the same group among the other images of the class, over at most n_query random query images."""
    q = np.sort(np.random.default_rng(0).permutation(len(x))[:n_query])
    cos, rel, own = x[q] @ x.T, y[q][:, None] == y[None], (np.arange(len(q)), q)
    cos[own], rel[own] = -np.inf, False
    return np.nanmean(retrieval_scores(cos, cos, rel)["ap"])


def one_class(c, x, part, others, k, seed, fine):
    z = step(x, x[:1], others, k, seed)[1]
    return {"coarse": c, "score": self_map(z, part) - self_map(x, part), "true_gain": self_map(z, fine) - self_map(x, fine)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg, seed = load_config(args.config), args.seed
    data = Data(cfg["datasets"][args.dataset])
    tr, classes, k, fine = data.coarse["train"], np.unique(data.coarse["train"]), data.pooled_k(seed), data.fine("train")
    x = [data.f["train"][tr == c] for c in classes]
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        parts = [o[0] for o in pool(delayed(step)(a, a[:1], None, int(n), seed) for a, n in zip(x, k))]
        stats = pool(delayed(class_stats)(a, p) for a, p in zip(x, parts))
        rows = pd.DataFrame(pool(delayed(one_class)(c, a, p, stats[:i] + stats[i + 1:], int(k[c]), seed, fine[tr == c])
                                 for i, (c, a, p) in enumerate(zip(classes, x, parts))))
    save(SPRINT / "results/transfer" / args.dataset / f"s{seed}", {"classes": rows}, cfg, seed=seed)
    print(args.dataset, seed, "score", round(rows.score.mean(), 4), "true gain", round(rows.true_gain.mean(), 4),
          "classes above 0:", int((rows.score > 0).sum()), "of", len(rows), "; correlation over classes", round(rows.score.corr(rows.true_gain), 2))


if __name__ == "__main__":
    main()
