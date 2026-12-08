"""Graph-based alternatives to k-means for R2 / R5 (docs/EXPERIMENT_CLUSTERING.md): Leiden community detection (Traag et al. 2019) and
diffusion-map spectral clustering (Coifman & Lafon 2006), both on the same kNN graph of the R2 feature space. fit(z, k, seed) returns cluster
labels: k clusters (the oracle K), or the method's own label-free number of clusters if k is None."""
import random
from functools import partial

import igraph as ig
import numpy as np
from scipy.sparse import csr_matrix, triu
from sklearn.neighbors import NearestNeighbors

from lsgen.eval.representation import K_MAX, cluster


def knn_graph(z, n_neighbors=15):
    """Symmetric kNN affinity with self-tuning Gaussian weights exp(-d_ij^2 / (s_i s_j)), s_i = distance from i to its n_neighbors-th
    neighbour (Zelnik-Manor & Perona 2004). Sparse (n, n). Classes with n <= n_neighbors (small val subsamples) use n - 1 neighbours."""
    n_neighbors = min(n_neighbors, len(z) - 1)
    return neighbour_graph(*NearestNeighbors(n_neighbors=n_neighbors).fit(z).kneighbors())  # no query: a point is not its own neighbour


def neighbour_graph(d, j):
    """knn_graph for given neighbour lists: j (n, k) the neighbours of each point (any order), d (n, k) their distances."""
    n, k = j.shape
    s = np.maximum(d.max(1), 1e-12)
    w = np.exp(-d ** 2 / (s[:, None] * s[j]))
    a = csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), j.ravel())), shape=(n, n))
    return a.maximum(a.T)


def leiden(a, resolution, seed=0):
    """Leiden partition of the weighted graph a maximising modularity at the given resolution (igraph's implementation)."""
    e = triu(a, 1).tocoo()
    g = ig.Graph(n=a.shape[0], edges=np.column_stack([e.row, e.col]).tolist())
    g.es["weight"] = e.data.tolist()
    ig.set_random_number_generator(random.Random(seed))
    return np.array(g.community_leiden("modularity", weights="weight", resolution=resolution, n_iterations=-1).membership)


def leiden_fit(z, k=None, seed=0, n_neighbors=15, resolution=1.0, steps=30):
    """Label-free: Leiden at the fixed resolution (1 = standard modularity). Oracle K: bisection of log10 resolution in [-3, 3] for the
    partition with k communities (the closest one found if no resolution gives exactly k)."""
    a = knn_graph(z, n_neighbors)
    if k is None:
        return leiden(a, resolution, seed)
    lo, hi, best = -3.0, 3.0, None
    for _ in range(steps):
        c = leiden(a, 10 ** ((lo + hi) / 2), seed)
        if best is None or abs(c.max() + 1 - k) < abs(best.max() + 1 - k):
            best = c
        if c.max() + 1 == k:
            break
        lo, hi = ((lo + hi) / 2, hi) if c.max() + 1 < k else (lo, (lo + hi) / 2)
    return best


def diffusion_spectrum(z, n_neighbors=15):
    """Eigenvalues (descending) and right eigenvectors psi_i of the random walk P = D^-1 A on the kNN graph of z."""
    return graph_spectrum(knn_graph(z, n_neighbors))


def graph_spectrum(a):
    """diffusion_spectrum of a given sparse affinity a."""
    a = a.toarray()
    d = a.sum(1)
    lam, v = np.linalg.eigh(a / np.sqrt(np.outer(d, d)))  # symmetric conjugate of P: same eigenvalues, deterministic
    return lam[::-1], v[:, ::-1] / np.sqrt(d)[:, None]


def eigengap(lam, k_max=K_MAX):
    """Label-free k: the largest eigengap lambda_k - lambda_{k+1} over k = 2..k_max (von Luxburg 2007)."""
    k_max = min(k_max, len(lam) - 2)
    return 2 + int(np.argmax(lam[1:k_max] - lam[2:k_max + 1]))


def eigengap_k(z, k_max=K_MAX, seed=0, n_neighbors=15):
    """K-hat of diffusion_fit (seed unused: the spectrum is deterministic), with its own search range k_max."""
    return eigengap(diffusion_spectrum(z, n_neighbors)[0], k_max)


def diffusion_fit(z, k=None, seed=0, n_neighbors=15, t=1):
    """Diffusion-map spectral clustering: diffusion coordinates psi_i lambda_i^t, k-means with k clusters on the first k - 1 non-trivial
    ones. Label-free k: the eigengap over k = 2..K_MAX, the search range of the k-means K-hat."""
    return graph_diffusion_fit(knn_graph(z, n_neighbors), k, seed, t)


def graph_diffusion_fit(a, k=None, seed=0, t=1):
    """diffusion_fit on a given sparse affinity a."""
    lam, psi = graph_spectrum(a)
    k = eigengap(lam) if k is None else k
    return cluster(psi[:, 1:k] * lam[1:k] ** t, k, seed)


FITS = {"leiden": leiden_fit, "diffusion": diffusion_fit}


def fitter(algorithm, **params):
    """fit(z, k, seed) of `algorithm` with the parameters of a config's `clustering` entry."""
    return partial(FITS[algorithm], **params)
