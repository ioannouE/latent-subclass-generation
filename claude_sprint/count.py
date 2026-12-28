"""Step 4 of claude_sprint/SPEC.md: K-hat of a class from a merge threshold learned on the other coarse classes (PLDA log-likelihood ratio, average linkage).
Fine labels only score (and give the `true` start, a diagnostic). CPU:
    SCRIPT=count CONFIG=claude_sprint/configs/count.yaml sbatch claude_sprint/slurm/cpu.sh
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from common import SPRINT, Data, readout, save
from gate import class_stats
from lsgen.utils import REPO_ROOT, load_config


def plda_llr(x, stats, ridge=1.0):
    """(N, N) log-likelihood ratio that two images of a class share their group, under the PLDA model of the given class_stats."""
    w, b, dof, n = (sum(t) for t in zip(*stats))
    lam, u = np.linalg.eigh(w / dof)
    white = u / np.sqrt(lam.clip(0) + ridge * lam.mean())
    b, v = np.linalg.eigh(white.T @ (b / n) @ white)
    b, z = b.clip(0), (x - x.mean(0)) @ (white @ v)
    total = b + 1  # variance of one image; b is shared by two images of the same group
    det = total ** 2 - b ** 2
    own = z ** 2 @ (1 / total - total / det) / 2
    return own[:, None] + own[None] + (z * (b / det)) @ z.T - 0.5 * np.log(det / total ** 2).sum()


def tree(x, stats):
    """Average-linkage tree; heights are minus the mean log-likelihood ratio, shifted to be positive per dataset-independent constant 0 = undecided."""
    d = -plda_llr(x, stats)
    np.fill_diagonal(d, 0)
    shift = d.min()
    t = linkage(squareform(d - shift * (1 - np.eye(len(d))), checks=False), "average")
    return t, shift


def height_for(t, shift, k):
    """Height halfway between the merges that leave k + 1 and k - 1 groups, i.e. a cut giving k groups."""
    h = t[:, 2] + shift
    return (h[len(h) - k] + h[len(h) - k + 1]) / 2 if k > 1 else h[-1]


def cut(t, shift, height):
    return int((t[:, 2] + shift > height).sum()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg, seed = load_config(args.config), args.seed
    data = Data(cfg["datasets"][args.dataset])
    tr, va, classes, k_true = data.coarse["train"], data.coarse["val"], np.unique(data.coarse["train"]), data.true_k()
    x = [data.f["train"][tr == c] for c in classes]
    est = pd.read_csv(REPO_ROOT / data.ds["khat"])
    sil = est[(est.estimator == "sil_pca50") & (est.seed == seed)].set_index("make_id").k.sort_index().to_numpy()
    starts = {"pooled": data.pooled_k(seed), "silhouette": sil, "ten": np.full(len(classes), 10), "true": k_true}
    rows = []
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for start, k in starts.items():
            for step in range(cfg["rounds"]):
                parts = pool(delayed(readout)(a, a[:1], n, seed) for a, n in zip(x, k))
                stats = pool(delayed(class_stats)(a, p[0]) for a, p in zip(x, parts))
                trees = pool(delayed(tree)(a, stats[:i] + stats[i + 1:]) for i, a in enumerate(x))
                heights = np.array([height_for(*t, n) for t, n in zip(trees, k)])
                new = np.array([min(cut(*t, np.median(np.delete(heights, i))), 100) for i, t in enumerate(trees)])
                rows += [{"start": start, "round": step, "coarse": c, "k_true": a, "k_in": b, "k_out": d} for c, a, b, d in zip(classes, k_true, k, new)]
                print(start, step, "K err in", np.abs(k - k_true).mean().round(2), "out", np.abs(new - k_true).mean().round(2), new.tolist(), flush=True)
                done, k = (new == k).all(), new
                if done or start == "true":
                    break
    save(SPRINT / "results/count" / args.dataset / f"s{seed}", {"counts": pd.DataFrame(rows)}, cfg, seed=seed)


if __name__ == "__main__":
    main()
