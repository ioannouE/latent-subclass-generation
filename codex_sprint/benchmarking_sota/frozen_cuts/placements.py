"""Frozen clustering components. Neither training nor query subclass labels enter here."""
import numpy as np
from scipy.cluster.hierarchy import linkage
import torch

from lsgen.methods.repr.ksub.model import init_prototypes, soft_prototypes
from partition import search
from merge_rule import centers, cut, fit_path


def predict_at_k(x, q, seed, k, tree, ward, strength):
    labels, steps = tree
    hard = cut(labels, steps, k)
    ward_labels = cut(np.arange(len(x)), ward, k)
    features = torch.from_numpy(x if x.flags.writeable else x.copy())
    parent = torch.zeros(len(x), dtype=torch.long)
    mu = init_prototypes(features, parent, [k], seed)[0].numpy()
    soft = soft_prototypes(features, parent, [k], seed)[0][0].numpy()
    banks = dict(ksub_init=mu, ksub_soft=soft, bucsfr=centers(x, hard, k),
                 ward_linkage=centers(x, ward_labels, k))
    assert all(np.isfinite(bank).all() and bank.shape == (k, x.shape[1]) for bank in banks.values())
    pred = {name: (q @ bank.T).argmax(1) for name, bank in banks.items()}
    pred["sprint_search"] = search(x, q, k, seed, strength=strength)
    return pred


def compare(x, q, seed, params, initialization, strength, pooled, persistent, oracle):
    initial, steps, threshold = fit_path(x, seed, initialization, **params)
    ward = linkage(x, method="ward")
    counts = dict(threshold=threshold, pooled=pooled, persistent=persistent, oracle=oracle)
    assert 1 <= min(counts.values()) <= max(counts.values()) <= len(steps)+1
    # Compute once per distinct K. The oracle can only index the frozen hierarchy.
    predictions = {}
    for k in dict.fromkeys(counts.values()):
        predictions[k] = predict_at_k(x, q, seed, k, (initial, steps), ward, strength)
    return initial, np.asarray(steps), counts, predictions
