"""Inductive metric refinement. Only training coarse labels enter the fit."""
import numpy as np
from numpy.linalg import inv as invert
from sklearn.preprocessing import normalize


def neighbors(query, bank, k, self_query=False):
    for start in range(0, len(query), 512):
        sims = query[start:start+512] @ bank.T
        if self_query:
            np.fill_diagonal(sims[:, start:], -np.inf)
        ids = np.argpartition(-sims, k-1, axis=1)[:, :k]
        yield start, ids, np.take_along_axis(sims, ids, axis=1)


def difference_cov(x, train, k):
    """Pooled within-coarse nuisance estimate. k=0 uses random pairs in expectation."""
    cov = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    for c in np.unique(train):
        z = x[train == c]
        if k == 0:
            delta = z - z.mean(0)
            cov += delta.T @ delta
            continue
        # Expand sum_ij (x_i-x_j)(x_i-x_j)' without storing n*k differences.
        j = np.concatenate([ids for _, ids, _ in neighbors(z, z, k, True)])
        weight = np.bincount(j.ravel(), minlength=len(z)) / k
        avg = np.stack([z[row].mean(0) for row in j])
        cross = z.T @ avg
        cov += z.T @ ((1 + weight[:, None]) * z) - cross - cross.T
    return cov / np.trace(cov) * len(cov)


def whiten(x, q, train, k, ridge):
    values, u = np.linalg.eigh(difference_cov(x, train, k))
    w = ((u / np.sqrt(ridge + values.clip(0))) @ u.T).astype(np.float32)
    return normalize(x @ w), normalize(q @ w)


def expand(query, bank, k, mix, self_query):
    out = np.empty_like(query)
    for start, j, s in neighbors(query, bank, k, self_query):
        weights = np.exp((s - s.max(1, keepdims=True)) / .07)
        avg = np.einsum("nk,nkd->nd", weights, bank[j])
        out[start:start+len(j)] = normalize(avg)
    return normalize((1 - mix) * query + mix * out)


def coarse_branch(x, q, train):
    """Ridge prediction, with leave-one-out training scores to control self influence."""
    labels = np.eye(len(np.unique(train)), dtype=np.float32)[np.unique(train, return_inverse=True)[1]]
    gram = x.T @ x
    gram.flat[::len(gram)+1] += np.trace(gram) / len(gram)
    inv = invert(gram.astype(np.float64)).astype(np.float32)
    beta = inv @ (x.T @ labels)
    h = (x @ inv * x).sum(1, keepdims=True)
    return (x @ beta - h * labels) / (1 - h), q @ beta


def refine(x, q, train, k=None, ridge=1., graph=0, mix=.5, coarse=0.):
    a, b = (x, q) if k is None else whiten(x, q, train, k, ridge)
    if graph:
        a, b = expand(a, a, graph, mix, True), expand(b, a, graph, mix, False)
    if coarse:
        scores, preds = coarse_branch(x, q, train)
        a = normalize(np.column_stack([a, coarse * scores]))
        b = normalize(np.column_stack([b, coarse * preds]))
    return a, b
