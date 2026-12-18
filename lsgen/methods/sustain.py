"""Unsupervised SUSTAIN (Love, Medin & Gureckis, Psych. Review 2004) on one coarse class's embeddings (docs/EXPERIMENT_CLUSTERING.md, "SUSTAIN").
Images arrive one at a time; the most active cluster wins and moves towards the image, unless its activation is below tau: then the image
is surprising and starts a new cluster. Adaptations to embeddings: the whole vector is one stimulus dimension (no per-PC attention), distances
are in units of the class's mean pairwise distance, and tau is chosen label-free by silhouette."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import silhouette_score

ETA = 0.0936                                      # published learning rate (Love et al. 2004)
TAUS = np.round(np.arange(0.2, 0.8001, 0.025), 3)  # recruitment thresholds searched; activation is exp(-1) = 0.37 at the mean pairwise distance


def sustain(x, tau, k_max, seed=0, attention=False, eta=ETA):
    """One pass over x (n, d) in random order (seed). Returns (cluster centres (k, d), lambda). Activation = exp(-lambda * city-block distance)
    (Eqs. 4-5 for one dimension), recruitment if the best is < tau (Eq. 11) and k < k_max, winner update (Eq. 12); with attention, lambda is
    learned (Eq. 13), otherwise it stays 1."""
    h, k, lam = np.zeros((k_max, x.shape[1])), 0, 1.0
    for q in x[np.random.default_rng(seed).permutation(len(x))]:
        d = np.abs(h[:k] - q).sum(1)
        if k == 0 or (np.exp(-lam * d.min()) < tau and k < k_max):
            h[k], win, dist, k = q, k, 0.0, k + 1
        else:
            win, dist = d.argmin(), d.min()
        h[win] += eta * (q - h[win])
        if attention:
            lam += eta * np.exp(-lam * dist) * (1 - lam * dist)
    return h[:k], lam


def sustain_fit(z, k_max, seed=0, attention=False):
    """(n,) cluster labels 0..K-1 of z (n, d): SUSTAIN at the tau of TAUS with the best silhouette, every point then assigned to its nearest
    cluster (empty ones dropped). One cluster if no tau gives two."""
    rng = np.random.default_rng(seed)
    x = z / pdist(z[rng.permutation(len(z))[:1000]], "cityblock").mean()
    best, labels = -np.inf, np.zeros(len(z), int)
    for tau in TAUS:
        c = np.unique(cdist(x, sustain(x, tau, k_max, seed, attention)[0], "cityblock").argmin(1), return_inverse=True)[1]
        if 0 < c.max() < len(z) - 1 and (s := silhouette_score(z, c)) > best:
            best, labels = s, c
    return labels


def sustain_k(z, k_max, seed=0, attention=False):
    """Label-free K-hat = number of clusters of sustain_fit."""
    return int(sustain_fit(z, k_max, seed, attention).max()) + 1
