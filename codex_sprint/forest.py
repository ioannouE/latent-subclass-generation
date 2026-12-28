"""Learn an out-of-sample embedding from scale-selective Ward cuts."""
import numpy as np
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import normalize

from mass import mass_mode


def make_tree(x, seed, fraction):
    rng = np.random.default_rng(seed)
    j = rng.choice(x.shape[1], round(x.shape[1] * fraction), replace=False)
    return linkage(normalize(x[:, j]), method="ward")


def persistence(tree):
    n = len(tree) + 1
    death = np.zeros(2*n - 1)
    death[tree[:, :2].astype(int).ravel()] = np.repeat(tree[:, 2], 2)
    birth, size = tree[:-1, 2:].T
    return size, np.log(death[n:-1].clip(1e-8) / birth.clip(1e-8))


def cut(tree, mass, scatter=0.):
    """Minimum additive cost pruning. A branch either remains intact or pays its children's costs."""
    n = len(tree) + 1
    cost = np.full(2*n - 1, (1 - 1/mass)**2)
    split = np.zeros(len(cost), bool)
    sse = np.zeros_like(cost)
    for node, (a, b, height, size) in enumerate(tree, n):
        i, j = int(a), int(b)
        sse[node] = sse[i] + sse[j] + height**2 / 2
        keep = (size / mass - 1)**2 + scatter * sse[node] / mass
        children = cost[i] + cost[j]
        split[node] = children < keep
        cost[node] = min(keep, children)
    group = np.arange(len(cost))
    for node in range(len(cost)-1, n-1, -1):
        if group[node] != node or not split[node]:
            group[tree[node-n, :2].astype(int)] = group[node]
    return np.unique(group[:n], return_inverse=True)[1]


def ridge_predictions(x, q, targets, penalty):
    """Leave-one-out predictions conditional on fixed pseudo-targets, not leave-one-out clustering."""
    z = x.astype(np.float64)
    gram = z.T @ z
    gram.flat[::len(gram)+1] += penalty * np.trace(gram) / len(gram)
    inv = np.linalg.inv(gram)
    beta = inv @ (z.T @ targets)
    h = (z @ inv * z).sum(1, keepdims=True)
    return ((z @ beta - h * targets) / (1 - h)).astype("f"), (q @ beta).astype("f")


def learn(x, q, train, seed, workers, trees=6, fraction=.5, scatter=0., coarse=.6,
          fine=.8, penalty=1., width=.12, power=2, fixed=None, targets_only=False):
    classes = np.unique(train)
    idx = [np.flatnonzero(train == c) for c in classes]
    forest = Parallel(n_jobs=workers)(
        delayed(make_tree)(x[i], seed*trees+b, fraction) for b in range(trees) for i in idx)
    scale = mass_mode([persistence(t) for t in forest], width, power)
    counts = {c: max(1, round(len(i)/scale)) for c, i in zip(classes, idx)}
    print("forest mass", scale, list(counts.values()))
    if scale < 3:
        raise ValueError("abstain: the estimated size is below three images")
    if max(counts.values()) > 120:
        raise ValueError("mass mode selected very small groups")
    if fixed is not None:
        counts = fixed
    targets = [np.unique(train, return_inverse=True)[1]]
    for b in range(trees):
        labels = np.zeros(len(x), int)
        offset = 0
        for c, i, t in zip(classes, idx, forest[b*len(idx):]):
            mass = scale if fixed is None else len(i) / counts[c]
            groups = cut(t, mass, scatter)
            labels[i] = offset + groups
            offset += groups.max()+1
        targets.append(labels)
    onehot = np.column_stack([np.eye(g.max()+1, dtype="f")[g] for g in targets])
    if targets_only:
        return onehot, scale, counts
    pred, val = ridge_predictions(x, q, onehot, penalty)

    def fuse(z, p):
        # Rectify weak negative votes. Keep the frozen embedding as an injective skip.
        c = p[:, :len(classes)].clip(0)
        f = p[:, len(classes):].clip(0) / np.sqrt(float(trees))
        return normalize(np.column_stack([z, coarse * normalize(c), fine * normalize(f)]).astype("f"))

    return fuse(x, pred), fuse(q, val), counts
