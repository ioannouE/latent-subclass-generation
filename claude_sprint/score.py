"""Scores of an embedding on val (fine labels only here): K-free retrieval, both readouts with the pooled K-hat, coverage, geometry and collapse checks.
As a script: the reference embeddings (frozen DINO, ksub, exemplar) under the same readouts. CPU:
    SCRIPT=score CONFIG=claude_sprint/configs/train.yaml sbatch claude_sprint/slurm/cpu.sh
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from common import SPRINT, Data, l2, readout, save
from lsgen.eval.clustering import diffusion_fit
from lsgen.eval.representation import hungarian_correct, knn_correct, r4_metric
from lsgen.eval.retrieval import retrieval_scores
from lsgen.utils import load_config


def means_readout(xtr, xva, part):
    """Val images to the nearest normalised mean of a partition of the train images."""
    mu = l2(np.stack([xtr[part == g].mean(0) for g in np.unique(part)]))
    return (xva @ mu.T).argmax(1)


def geometry(x, y):
    """d0/d1 (same subclass vs same class) and, against collapse, R4's variance ratio and effective rank of the subclasses."""
    d = 2 - 2 * x @ x.T
    same, off = y[:, None] == y[None], ~np.eye(len(y), dtype=bool)
    return {"d01": d[same & off].mean() / d[~same].mean(), **r4_metric(x, y)(np.arange(len(y)))}


def score_class(c, xtr, xva, ytr, yva, k, seed):
    cos = xva @ xtr.T
    r = retrieval_scores(cos, cos, yva[:, None] == ytr[None])
    z = PCA(min(50, len(xtr) - 1), random_state=seed).fit_transform(xtr)
    pred = {"km": readout(xtr, xva, k, seed)[1], "diff": means_readout(xtr, xva, diffusion_fit(z, k, seed))}
    images = pd.DataFrame({"coarse": c, "image": np.arange(len(xva)), "map": r["ap"], "p5": r["p5"],
                           **{f"acc_{n}": hungarian_correct(yva, p).astype(float) for n, p in pred.items()}})
    cover = {f"cover_{n}": (images.groupby(yva)[f"acc_{n}"].mean() >= .5).mean() for n in pred}
    return images, {"coarse": c, **cover, **geometry(xva, yva), "spread": 1 - np.linalg.norm(xva.mean(0)) ** 2}


def score(data, ztr, zva, k, seed, pool):
    """(per val image, per coarse class) tables of one embedding."""
    tr, va, ytr, yva = data.coarse["train"], data.coarse["val"], data.fine("train"), data.fine("val")
    images, rows = zip(*pool(delayed(score_class)(c, ztr[tr == c], zva[va == c], ytr[tr == c], yva[va == c], int(k[c]), seed) for c in np.unique(tr)))
    images, rows = pd.concat(images), pd.DataFrame(rows)
    knn = knn_correct(ztr, tr, zva, va)
    return images, rows.assign(knn_coarse=[knn[va == c].mean() for c in rows.coarse])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    data, images, rows = Data(cfg["datasets"][args.dataset]), [], []
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for arm, run in {"dino": data.ds["backbone"], **data.ds["references"]}.items():
            z = [data.features(run.format(seed=args.seed), s) for s in ("train", "val")]
            i, r = score(data, *z, data.pooled_k(args.seed), args.seed, pool)
            images.append(i.assign(arm=arm, seed=args.seed))
            rows.append(r.assign(arm=arm, seed=args.seed))
            print(arm, i.groupby("coarse")[["map", "acc_km", "acc_diff"]].mean().mean().round(4).to_dict(), flush=True)
    save(SPRINT / "results/train" / args.dataset / f"references_s{args.seed}", {"images": pd.concat(images), "classes": pd.concat(rows)}, cfg, seed=args.seed)


if __name__ == "__main__":
    main()
