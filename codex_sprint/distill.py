"""Convert size-regularized train partitions into a coarse-label-free test embedding."""
from joblib import Parallel, delayed
import numpy as np
from sklearn.preprocessing import normalize

from forest import ridge_predictions
from partition import search


def pseudo_targets(x, train, counts, seed, workers, strength):
    # Hard nearest-centroid targets after split-merge. The label spaces are disjoint.
    if strength is None:
        from validate import assign
        parts = Parallel(n_jobs=workers)(
            delayed(assign)(x[train == c], x[train == c], k, seed) for c, k in counts.items())
    else:
        parts = Parallel(n_jobs=workers)(
            delayed(search)(x[train == c], x[train == c], k, seed, strength=strength)
            for c, k in counts.items())
    codes = np.zeros((len(x), len(counts) + sum(counts.values())), dtype="f")
    offset = len(counts)
    for j, ((c, k), p) in enumerate(zip(counts.items(), parts)):
        i = np.flatnonzero(train == c)
        codes[i, j] = 1
        codes[i, p+offset] = 1
        offset += k
    return codes


def distill(base, train, counts, seed, workers, coarse=.5, fine=.6, strength=.12, penalty=1.):
    targets = pseudo_targets(base[0], train, counts, seed, workers, strength)
    pred = ridge_predictions(*base, targets, penalty)
    return fuse(base, pred, len(counts), coarse, fine)


def fuse(base, pred, n_classes, coarse, fine):
    out = []
    for z, scores in zip(base, pred):
        c = normalize(scores[:, :n_classes].clip(0))
        f = normalize(scores[:, n_classes:].clip(0))
        out.append(normalize(np.column_stack([z, coarse*c, fine*f])))
    return tuple(out)

def ablate(bank, train, counts, seed, workers):
    base = tuple(normalize(np.column_stack([d, k])) for d, k in zip(bank["dino"], bank["ksub"]))
    for strength, name in [(None, "plain_teacher"), (0., "no_penalty"), (.12, "repaired")]:
        targets = pseudo_targets(base[0], train, counts, seed, workers, strength)
        pred = ridge_predictions(*base, targets, 1.)
        bank[name] = fuse(base, pred, len(counts), .5, .6)
        if strength:
            bank["only_coarse"] = fuse(base, pred, len(counts), .5, 0)
            bank["only_fine"] = fuse(base, pred, len(counts), 0, .6)
