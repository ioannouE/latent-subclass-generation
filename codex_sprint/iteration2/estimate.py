"""Fit Ward trees on training DINO only, storing compact cut labels for later use."""
import os
import sys

import numpy as np
from joblib import Parallel, delayed

from common import settings, inputs, record
from forest import cut, make_tree, persistence
from mass import mass_mode
from validate import pooled


def fit(x, y, seed, params, fallback, workers):
    classes = np.unique(y)
    assert np.array_equal(classes, np.arange(len(classes)))
    idx = [np.flatnonzero(y == c) for c in classes]
    trees = params["trees"]
    forest = Parallel(n_jobs=workers, verbose=5)(
        delayed(make_tree)(x[i], seed*trees+b, params["fraction"]) for b in range(trees) for i in idx)
    mass = mass_mode([persistence(t) for t in forest], params["width"], params["power"])
    counts = np.array([max(1, round(len(i)/mass)) for i in idx])
    abstain = mass < params["min_mass"] or counts.max() > params["max_count"]
    if abstain:
        counts = np.array([fallback[c] for c in classes])
    assert np.all((counts > 0) & (counts <= np.bincount(y)))
    cuts = np.empty((len(x), trees), dtype=np.int32)
    for b in range(trees):
        offset = 0
        for c, i in enumerate(idx):
            size = len(i) / counts[c] if abstain else mass
            groups = cut(forest[b*len(idx)+c], size)
            cuts[i, b] = offset + groups
            offset += groups.max()+1
    return counts, cuts, float(mass), bool(abstain)


def run(task):
    cfg, seed, paths, recipe, data, out = settings(task)
    ids, x, y = inputs(data, recipe, "train")
    old = pooled(paths["pooled_counts"], seed)
    assert set(old) == set(y)
    counts, cuts, mass, fallback = fit(x, y, seed, cfg["forest"], old, int(os.environ["SLURM_CPUS_PER_TASK"]))
    print(recipe["labels"], seed, len(y), mass, counts, "fallback", fallback)
    np.savez_compressed(out / "trees.npz", ids=ids, counts=counts, cuts=cuts, y=y)
    record(task, "estimate", samples=len(y), counts=counts.tolist(), mass=mass,
           fallback=fallback, pooled=[int(old[c]) for c in range(len(counts))])


if __name__ == "__main__":
    run(int(sys.argv[1]))
