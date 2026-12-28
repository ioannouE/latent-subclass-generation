"""A single representation combining evidence from tree cuts and repaired partitions."""
import numpy as np
from sklearn.preprocessing import normalize

from distill import pseudo_targets
from forest import learn, ridge_predictions


def joint(dino, ksub, train, seed, workers, forest, coarse, fine, strength, penalty):
    """Fit on two aligned pairs of train/query arrays. No query labels or true counts."""
    cuts, _, counts = learn(*dino, train, seed, workers, targets_only=True, **forest)
    base = tuple(normalize(np.column_stack([d, k])) for d, k in zip(dino, ksub))
    repaired = pseudo_targets(base[0], train, counts, seed, workers, strength)
    c = len(counts)
    # DINO predicts recurring tree membership. Both views predict repaired groups.
    tree_scores = ridge_predictions(*dino, cuts[:, c:], penalty)
    coarse_and_fine = ridge_predictions(*base, repaired, penalty)
    out = []
    for z, tree, p in zip(base, tree_scores, coarse_and_fine):
        parent = normalize(p[:, :c].clip(0))
        votes = normalize(np.column_stack([normalize(tree.clip(0)), normalize(p[:, c:].clip(0))]))
        out.append(normalize(np.column_stack([z, coarse*parent, fine*votes])))
    return tuple(out), counts
