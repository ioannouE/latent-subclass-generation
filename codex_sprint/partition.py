"""Split and merge search for a soft size prior on spherical k-means."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


def objective(sums, sizes, strength):
    # Maximize the sum of resultant lengths with a chi-square mass penalty.
    mass = sizes.mean()
    return np.linalg.norm(sums, axis=1).sum() - strength * ((sizes - mass)**2).sum() / mass


def statistics(x, labels, k):
    membership = np.eye(k, dtype=x.dtype)[labels]
    return membership.T @ x, membership.sum(0)


def improve(x, labels, k, strength, seed, rounds):
    """Consider replacing one pair by its union and dividing a disjoint third cluster."""
    sums, sizes = statistics(x, labels, k)
    best = objective(sums, sizes, strength)
    for step in range(rounds):
        norms = np.linalg.norm(sums, axis=1)
        merged = np.sqrt(np.maximum(0, norms[:, None]**2 + norms**2 + 2*sums @ sums.T))
        change = merged - norms[:, None] - norms - 2*strength*np.outer(sizes, sizes)/sizes.mean()
        np.fill_diagonal(change, -np.inf)
        candidate = None
        gain = 0.
        for c in range(k):
            if sizes[c] < 4:
                continue
            part = x[labels == c]
            if np.all(part == part[0]):
                continue
            split = KMeans(2, n_init=2, random_state=seed+step).fit_predict(part)
            u, n = statistics(part, split, 2)
            delta = np.linalg.norm(u, axis=1).sum() - norms[c] + 2*strength*n.prod()/sizes.mean()
            allowed = change.copy()
            allowed[c, :] = allowed[:, c] = -np.inf
            i, j = np.unravel_index(allowed.argmax(), allowed.shape)
            if delta + allowed[i, j] > gain:
                gain = delta + allowed[i, j]
                candidate = (i, j, c, split)
        if candidate is None:
            break
        i, j, c, split = candidate
        labels = labels.copy()
        labels[labels == j] = i
        labels[labels == c] = np.where(split, j, c)
        sums, sizes = statistics(x, labels, k)
        best = objective(sums, sizes, strength)
        for _ in range(10):
            # Reject synchronous updates which overshoot the size penalty.
            new = (x @ normalize(sums).T - 2*strength*sizes/sizes.mean()).argmax(1)
            u, n = statistics(x, new, k)
            score = objective(u, n, strength)
            if n.min() == 0 or score <= best + 1e-5:
                break
            labels, sums, sizes, best = new, u, n, score
    return normalize(sums), best


def search(x, q, k, seed, strength=.04, rounds=10, starts=3):
    proposals = []
    for r in range(starts):
        labels = KMeans(k, n_init=5, random_state=seed+100*r).fit_predict(x)
        proposals.append(improve(x, labels, k, strength, seed+r, rounds))
    centers, _ = max(proposals, key=lambda pair: pair[1])
    return (q @ centers.T).argmax(1)
