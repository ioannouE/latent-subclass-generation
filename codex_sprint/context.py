"""Local prediction of scale-conditioned branches from the training set."""
import numpy as np
from sklearn.preprocessing import normalize

from geometry import neighbors


def vote(query, bank, targets, k, self_query):
    out = np.zeros((len(query), targets.shape[1]), dtype="f")
    for start, j, s in neighbors(query, bank, k, self_query):
        prob = np.exp((s - s.max(1, keepdims=True)) / .07)
        prob /= prob.sum(1, keepdims=True)
        out[start:start+len(j)] = np.einsum("nk,nkd->nd", prob, targets[j])
    return out


def contextual(bank, targets, n_coarse, scale, cfg):
    """Use one bank for every query. Never condition neighbors on validation labels."""
    result = []
    k = max(2, round(scale**.5))
    for i, z in enumerate(bank):
        p = vote(z, bank[0], targets, k, i == 0)
        c = normalize(p[:, :n_coarse])
        f = normalize(p[:, n_coarse:])
        result.append(normalize(np.column_stack([z, cfg["coarse"]*c, cfg["fine"]*f])))
    return tuple(result)
