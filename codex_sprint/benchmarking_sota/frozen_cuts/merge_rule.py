"""BuCSFR pair cost with fixed embeddings and nested unions instead of repeated k-means."""
from heapq import heappop, heappush

import numpy as np
from scipy.linalg import cholesky
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


def length(x):
    """Use det(I+AB)=det(I+BA) and Cholesky to avoid overflow on full DINO."""
    n, d = x.shape
    gram = x @ x.T if n < d else x.T @ x
    gram *= d / (16 * n)
    gram.flat[::len(gram)+1] += 1
    root = cholesky(gram, lower=True, overwrite_a=True, check_finite=False)
    return float((n+d) * np.log2(root.diagonal()).sum())


def merge_path(x, initial, threshold):
    """Return all merges and K just before the first rejected pair. No oracle input."""
    x = np.asarray(x, dtype=np.float64)
    groups = {i: x[initial == i] for i in range(int(initial.max())+1)}
    assert all(len(g) for g in groups.values()) and np.isfinite(x).all()
    costs = {i: length(g) for i, g in groups.items()}
    heap = []

    def add(i, j):
        union = length(np.vstack((groups[i], groups[j])))
        info = costs[i] + costs[j] - union
        small = j if len(groups[i]) >= len(groups[j]) else i
        # Maximize the reciprocal of L_small / I. This extends the ordering past I=0
        # only for forced fixed-count cuts, never for threshold acceptance.
        heappush(heap, (-info / costs[small], i, j, union))

    initial_k = len(groups)
    for j in range(initial_k):
        for i in range(j):
            add(i, j)
    steps, selected = [], None
    while len(groups) > 1:
        key, i, j, cost = heappop(heap)
        if i not in groups or j not in groups:
            continue
        gain = -key
        if selected is None and gain <= 1 / threshold:
            selected = len(groups)
        node = initial_k + len(steps)
        steps.append((i, j, gain))
        merged = np.vstack((groups.pop(i), groups.pop(j)))
        groups[node], costs[node] = merged, cost
        for other in groups:
            if other != node:
                add(other, node)
    return steps, selected if selected is not None else 1


def fit_path(x, seed, initialization, initial, threshold):
    labels = KMeans(min(initial, len(x)), random_state=seed, **initialization).fit_predict(x)
    assert np.unique(labels).size == min(initial, len(x))
    steps, k = merge_path(x, labels, threshold)
    return labels, steps, k


def cut(labels, steps, k):
    """Recover a partition from a linkage whose leaves are the initial clusters."""
    n = len(steps)+1
    assert 1 <= k <= n
    parent = np.arange(2*n-1)
    for t, (a, b, *_) in enumerate(steps[:n-k]):
        parent[int(a)] = parent[int(b)] = n+t
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    result = np.unique(parent[labels], return_inverse=True)[1]
    assert np.unique(result).size == k
    return result


def centers(x, labels, k):
    sums = np.zeros((k, x.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, x)
    return normalize(sums).astype("f")
