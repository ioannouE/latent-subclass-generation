"""Iteration 2 pseudo-label prediction. The input pair is (train, query)."""
import numpy as np
from sklearn.preprocessing import normalize

from distill import pseudo_targets


def concatenate(dino, ksub):
    return tuple(normalize(np.column_stack([d, k])) for d, k in zip(dino, ksub))


def regression(bank, targets, penalty):
    """As in iteration 1, but also retain the linear map for future images."""
    x, query = bank
    z = x.astype(np.float64)
    gram = z.T @ z
    gram.flat[::len(gram)+1] += penalty * np.trace(gram) / len(gram)
    inv = np.linalg.inv(gram)
    beta = inv @ (z.T @ targets)
    h = (z @ inv * z).sum(1, keepdims=True)
    fitted = ((z @ beta - h * targets) / (1 - h)).astype("f")
    return (fitted, (query @ beta).astype("f")), beta


def onehot(cuts):
    return np.column_stack([np.eye(g.max()+1, dtype="f")[g] for g in cuts.T])


def centered(y, targets):
    """Subtract training occupancy in each parent. No query labels needed."""
    result = targets.copy()
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        result[i] -= targets[i].mean(0)
    return result


def within_permutation(y, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(len(y))
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        perm[i] = rng.permutation(i)
    return perm


def train_targets(base, cuts, y, counts, seed, workers, params):
    groups = pseudo_targets(base[0], y, counts, seed, workers, params["strength"])
    return onehot(cuts), groups


def transform(dino, base, targets, y, seed, params, variant, save=None):
    """Joint, centered conditional, or occupancy-preserving shuffled targets."""
    tree, groups = targets
    nc = len(np.unique(y))
    if variant == "conditional":
        tree = centered(y, tree)
        groups = np.column_stack([groups[:, :nc], centered(y, groups[:, nc:])])
    elif variant == "shuffled":
        perm = within_permutation(y, seed)
        tree, groups = tree[perm], groups[perm]
    elif variant != "joint":
        raise ValueError(variant)
    t, tree_map = regression(dino, tree, params["penalty"])
    p, group_map = regression(base, groups, params["penalty"])
    if save is not None:
        np.savez(save, tree_map=tree_map, group_map=group_map, nc=nc, variant=variant,
                 coarse=params["coarse"], fine=params["fine"])
    return tuple(fuse(z, a, b, nc, variant, params) for z, a, b in zip(base, t, p))


def fuse(z, tree, scores, nc, variant, params):
    parent = normalize(scores[:, :nc].clip(0))
    fine = scores[:, nc:]
    if variant != "conditional":
        tree, fine = tree.clip(0), fine.clip(0)
    votes = normalize(np.column_stack([normalize(tree), normalize(fine)]))
    return normalize(np.column_stack([z, params["coarse"]*parent, params["fine"]*votes]))
