"""Exemplar similarities (docs/EXPERIMENT_EXEMPLAR.md): how strongly each query image is linked to every gallery image of its coarse class,
without subclasses, prototypes or K. Inputs are L2-normalised frozen features of one coarse class; no labels are used."""
import numpy as np
from scipy.sparse import csr_matrix, diags

from lsgen.eval.clustering import knn_graph


def self_tuned(q, x, n_neighbors=15):
    """(Q, N) GCM-style similarity exp(-d^2 / (s_q s_x)) with a sensitivity per image: s = distance to its n_neighbors-th gallery neighbour
    (Zelnik-Manor & Perona 2004). Equal attention to all dimensions."""
    dist = lambda a: np.sqrt(np.maximum(2 - 2 * a @ x.T, 0))  # noqa: E731
    d, dx = dist(q), dist(x)
    s_q = np.maximum(np.partition(d, n_neighbors - 1, 1)[:, n_neighbors - 1], 1e-12)
    s_x = np.maximum(np.partition(dx, n_neighbors, 1)[:, n_neighbors], 1e-12)  # column 0 is the image itself
    return np.exp(-d ** 2 / (s_q[:, None] * s_x[None]))


def chained(q, x, steps, n_neighbors=15):
    """{t: (Q, N)} similarity chained through the gallery: a walk enters the kNN graph of x at the query's n_neighbors most similar images
    and takes t random-walk steps; visit probabilities are divided by node degree, so well-connected images are not favoured."""
    a = knn_graph(x, n_neighbors)
    deg = np.asarray(a.sum(1)).ravel()
    step_t = (diags(1 / deg) @ a).T.tocsr()  # transpose of the random walk P = D^-1 A
    s = self_tuned(q, x, n_neighbors)
    enter = np.argsort(-s, 1, kind="stable")[:, :n_neighbors]
    w = np.take_along_axis(s, enter, 1)
    w /= w.sum(1, keepdims=True)
    p = csr_matrix((w.ravel(), (np.repeat(np.arange(len(q)), n_neighbors), enter.ravel())), shape=s.shape).T
    out = {}
    for t in range(1, max(steps) + 1):
        p = step_t @ p
        if t in steps:
            out[t] = p.T.toarray() / deg
    return out
