"""Frozen-feature adaptation of BeCarefulOfYournaoke/BuCSFR (utils/utils.py and moco/builder.py)."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F


def length(scatter, n, d):
    return (n + d) / 2 * np.linalg.slogdet(np.eye(len(scatter)) + d / (16 * n) * scatter)[1] / np.log(2)


def merge(x, assignment, threshold):
    """One disjoint round, ordered by coding length of the smaller set over mutual information."""
    _, ids, n = np.unique(assignment, return_inverse=True, return_counts=True)
    groups = [x[ids == j].astype(float) for j in range(len(n))]
    scatter = [g.T @ g for g in groups]
    d = x.shape[1]
    cost = [length(s, size, d) for s, size in zip(scatter, n)]
    edges = []
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            size = n[i] + n[j]
            # det(I + XX^T) = det(I + X^TX). Small Cars clusters benefit most.
            if size < d:
                union = np.vstack([groups[i], groups[j]])
                matrix = union @ union.T
            else:
                matrix = scatter[i] + scatter[j]
            info = cost[i] + cost[j] - length(matrix, size, d)
            if info > 0:
                ratio = cost[j if n[i] >= n[j] else i] / info
                if 0 < ratio < threshold:
                    edges.append((ratio, i, j))
    used, remap = set(), np.arange(len(n))
    for _, i, j in sorted(edges):
        if i not in used and j not in used:
            used.update([i, j])
            remap[j] = i
    return np.unique(remap[ids], return_inverse=True)[1]


def hierarchy(x, y, counts, threshold, seed):
    ids, centers, sizes = np.empty(len(y), int), [], []
    for c, k in enumerate(counts):
        z = x[y == c]
        initial = KMeans(min(len(z), k), random_state=seed, n_init=1).fit_predict(z)
        labels = merge(z, initial, threshold)
        ids[y == c] = labels + len(centers)
        sizes.append(int(labels.max()) + 1)
        centers.extend(z[labels == j].mean(0) for j in range(sizes[-1]))
    return ids, normalize(np.stack(centers)), sizes


def contrast(q, k, bank, same, prototypes, temperature):
    own = (q * k).sum(1, keepdim=True)
    logits = q @ bank.T
    weights = torch.zeros_like(logits)
    if prototypes is not None:
        centers, ids = prototypes
        p = (bank @ centers.T / 0.01).softmax(1)[:, ids].T

        def sample(prob):
            prob = prob * same
            return torch.bernoulli((prob / prob.amax(1, keepdim=True).clamp_min(1e-30)).clamp(0, .999))

        pos = sample(p)
        neg = sample(1 - p) + (~same).float()
        logits = logits * (pos + neg)
        sim = (k @ bank.T / .1).masked_fill(pos == 0, -torch.inf)
        weights = (sim - sim.amax(1, keepdim=True).nan_to_num(neginf=0)).exp()
    target = F.normalize(torch.cat([torch.ones_like(own), weights], 1), p=1)
    return F.cross_entropy(torch.cat([own, logits], 1) / temperature, target)
