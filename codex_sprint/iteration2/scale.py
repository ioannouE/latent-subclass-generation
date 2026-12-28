"""Ablate the scale at which to prune trees, keeping assignments' K fixed."""
import json
import os
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from common import ROOT, settings, inputs, record
from evaluate import evaluate_pair
from forest import make_tree, cut, ridge_predictions
from lsgen.utils import load_config, sha256_file
from predict import onehot, within_permutation


def targets_at(forest, idx, trees, n, mass):
    cuts = np.empty((n, trees), dtype=np.int32)
    for b in range(trees):
        offset = 0
        for c, i in enumerate(idx):
            labels = cut(forest[b*len(idx)+c], mass)
            cuts[i, b] = labels + offset
            offset += labels.max()+1
    return cuts


def embed(bank, y, cuts, params):
    nc = len(np.unique(y))
    targets = np.column_stack([np.eye(nc, dtype="f")[y], onehot(cuts)])
    pred = ridge_predictions(*bank, targets, params["penalty"])
    output = []
    for z, scores in zip(bank, pred):
        c = normalize(scores[:, :nc].clip(0))
        f = normalize(scores[:, nc:].clip(0))
        output.append(normalize(np.column_stack([z, params["coarse"]*c, params["fine"]*f]).astype("f")))
    return tuple(output)


def run(task):
    cfg, seed, _, recipe, data, out = settings(task)
    assert recipe["labels"] in ["maskcon_new", "cifar100"]
    params = load_config(ROOT / "configs/scale.yaml")
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    (tr, x, y), (val, q, v) = [inputs(data, recipe, s) for s in ("train", "val")]
    est = json.loads((out / "estimate.json").read_text())
    assert not est["fallback"]
    mass = est["mass"]
    counts = dict(enumerate(est["counts"]))
    idx = [np.flatnonzero(y == c) for c in counts]
    trees = cfg["forest"]["trees"]
    forest = Parallel(n_jobs=workers)(
        delayed(make_tree)(x[i], seed*trees+b, cfg["forest"]["fraction"]) for b in range(trees) for i in idx)
    cuts = {name: targets_at(forest, idx, trees, len(x), factor*mass) for name, factor in params["scales"].items()}
    with np.load(out / "trees.npz") as reference:
        np.testing.assert_array_equal(reference["cuts"], cuts["estimated"])
    cuts["permuted"] = cuts["estimated"][within_permutation(y, seed)]
    save = out / "scale"
    save.mkdir(exist_ok=True)
    rows, assignments = [], []
    for name, codes in cuts.items():
        pair = embed((x, q), y, codes, params)
        r, a = evaluate_pair(data, recipe["labels"], (tr, val), y, v, pair, counts, seed, workers,
                             cfg["readout"], save / f"{name}_centers.npz")
        print(name, pair[0].shape, r[["acc", "ap", "coverage", "pr_subclass"]].mean().to_dict())
        rows.append(r.assign(method=name, seed=seed, dim=pair[0].shape[1]))
        assignments.append(a.assign(method=name, seed=seed))
        pd.concat(rows).to_csv(save / "scores.csv", index=False)
        del pair
    pd.concat(assignments).to_csv(save / "assignments.csv.gz", index=False)
    record(task, "scale", split="val", train=len(tr), queries=len(val), methods=list(cuts),
           params=params, tree_hash=sha256_file(out / "trees.npz"), score_hash=sha256_file(save / "scores.csv"))


if __name__ == "__main__":
    run(int(sys.argv[1]))
