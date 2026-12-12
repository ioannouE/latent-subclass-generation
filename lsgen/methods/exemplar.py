"""Exemplar similarities (docs/EXPERIMENT_EXEMPLAR.md): how strongly each query image is linked to every gallery image of its coarse class,
without subclasses, prototypes or K. Inputs are L2-normalised frozen features of one coarse class; no labels are used."""
import numpy as np
from scipy.sparse import csr_matrix, diags

from lsgen.eval.clustering import knn_graph
from lsgen.eval.representation import cluster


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
    p = csr_matrix((w.ravel(), (np.repeat(np.arange(len(q)), n_neighbors), enter.ravel())), shape=s.shape).T.toarray()
    out = {}
    for t in range(1, max(steps) + 1):
        p = step_t @ p
        if t in steps:
            out[t] = p.T / deg
    return out


def walk_support(x, steps, n_neighbors=15, n_start=256, seed=0):
    """{t: median effective number of images a t-step walk from one image reaches}, the participation ratio 1 / sum_j p_j^2 of its visit
    distribution on the kNN graph of x, over n_start random start images. Label-free."""
    a = knn_graph(x, n_neighbors)
    p = diags(1 / np.asarray(a.sum(1)).ravel()) @ a
    start = np.random.default_rng(seed).choice(len(x), min(n_start, len(x)), replace=False)
    v = np.zeros((len(start), len(x)))
    v[np.arange(len(start)), start] = 1
    out = {}
    for t in range(1, max(steps) + 1):
        v = np.asarray(v @ p)
        if t in steps:
            out[t] = float(np.median(1 / (v ** 2).sum(1)))
    return out


def plateau_steps(support, n):
    """Walk length at which the walk's reach grows least when the walk is doubled (the walk has filled a group of similar images and not yet
    left it), among lengths t with 2t in `support` that reach at most half of the n images (beyond, it fills the whole class)."""
    ts = [t for t in sorted(support) if 2 * t in support and support[t] <= n / 2]
    return min(ts, key=lambda t: support[2 * t] / support[t]) if ts else min(support)


def train_similarity(x, kind, n_neighbors=15, steps=9, tau=0.05):
    """(N, N) float32 target similarity between the train images of one coarse class, rows scaled to a maximum of 1, zero diagonal. "chained":
    P^steps D^-1 of the kNN graph (as `chained`, but the walk starts at the image itself, so its entry hop is one more step); "cosine":
    exp(cos / tau), no chaining."""
    if kind == "chained":
        a = knn_graph(x, n_neighbors)
        deg = np.asarray(a.sum(1)).ravel()
        s, p = np.diag(1 / deg), diags(1 / deg) @ a
        for _ in range(steps):
            s = p @ s
    else:
        s = np.exp(x @ x.T / tau)
    np.fill_diagonal(s, 0)
    return (s / s.max(1, keepdims=True)).astype(np.float32)


def chain_k(z, k_max=60, seed=0, t=8, n_neighbors=15, min_ratio=0.5):
    """Label-free K-hat by chaining: over-split the class into min(k_max, n // 5) k-means pieces, follow t-step walks on the kNN graph from each
    piece, and merge pieces the walks mix. M_ab = share of a t-step walk started uniformly in piece a that ends in b; the pair's density ratio
    (M_ab / n_b + M_ba / n_a) / (M_aa / n_a + M_bb / n_b) is 1 when the walks have mixed them completely. The pair with the highest ratio is merged
    while it is >= min_ratio. Returns the number of groups left."""
    labels = cluster(z, max(2, min(k_max, len(z) // 5)), seed, n_init=3)
    a = knn_graph(z, n_neighbors)
    p = diags(1 / np.asarray(a.sum(1)).ravel()) @ a
    onehot = np.eye(labels.max() + 1)[labels]  # (n, k0)
    n = onehot.sum(0)
    v = onehot.T / n[:, None]  # walks start uniformly in each piece
    for _ in range(t):
        v = np.asarray(v @ p)
    m = v @ onehot  # (k0, k0) M_ab
    while len(n) > 1:
        dens = m / n[None]  # density of a's walk in b
        ratio = (dens + dens.T) / (np.diag(dens)[:, None] + np.diag(dens)[None])
        np.fill_diagonal(ratio, -np.inf)
        i, j = np.unravel_index(np.argmax(ratio), ratio.shape)
        if ratio[i, j] < min_ratio:
            break
        m[i] = (n[i] * m[i] + n[j] * m[j]) / (n[i] + n[j])  # walks from the union start uniformly in it
        m[:, i] += m[:, j]
        n[i] += n[j]
        m, n = np.delete(np.delete(m, j, 0), j, 1), np.delete(n, j)
    return len(n)
