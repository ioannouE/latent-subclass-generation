"""Graph-based alternatives to k-means for R2 / R5 (docs/EXPERIMENT_CLUSTERING.md): Leiden community detection (Traag et al. 2019) and
diffusion-map spectral clustering (Coifman & Lafon 2006), both on the same kNN graph of the R2 feature space. fit(z, k, seed) returns cluster
labels: k clusters (the oracle K), or the method's own label-free number of clusters if k is None.
Below them, a soft alternative: a von Mises-Fisher mixture on the unit sphere, fitted by EM (docs/EXPERIMENT_SOFT.md, M2)."""
import random
from functools import partial

import igraph as ig
import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.special import gammaln, ive, logsumexp
from sklearn.neighbors import NearestNeighbors

from lsgen.eval.representation import K_MAX, cluster, cluster_space, l2norm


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


# ---- von Mises-Fisher mixture: x (n, d) on the unit sphere, K components with means mu_g and weights pi_g, one kappa for all, optionally plus
# a uniform background as the last component. Parameters p = {mu (K, d), kappa, pi (K,) or (K + 1,) with the background}.
def vmf_kappa(r_bar, d):
    """Maximum-likelihood kappa for a mean resultant length r_bar: Banerjee et al. (JMLR 2005), refined by 3 Newton steps (Sra 2012) so that
    the M-step is exact and EM cannot lower the likelihood. r_bar is capped at 0.999 (near-duplicate groups)."""
    r_bar = min(r_bar, 0.999)
    kappa = r_bar * (d - r_bar ** 2) / (1 - r_bar ** 2)
    for _ in range(3):
        a = ive(d / 2, kappa) / ive(d / 2 - 1, kappa)
        kappa -= (a - r_bar) / (1 - a ** 2 - (d - 1) / kappa * a)
    return kappa


def mixture_e_step(x, p):
    """Responsibilities (one column per component) and the mean log-likelihood per image."""
    k, d = p["mu"].shape
    v = d / 2 - 1
    log_c = v * np.log(p["kappa"]) - d / 2 * np.log(2 * np.pi) - np.log(ive(v, p["kappa"])) - p["kappa"]
    log_p = log_c + p["kappa"] * x @ p["mu"].T
    if len(p["pi"]) > k:  # uniform density: 1 / area of the sphere
        log_p = np.column_stack([log_p, np.full(len(x), gammaln(d / 2) - np.log(2) - d / 2 * np.log(np.pi))])
    with np.errstate(divide="ignore"):  # pi = 0: an empty component stays empty
        log_p = log_p + np.log(p["pi"])
    total = logsumexp(log_p, axis=1)
    return np.exp(log_p - total[:, None]), total.mean()


def mixture_m_step(x, r, k, kappa=None):
    """Parameters from responsibilities r (n, k), or (n, k + 1) with the background last; kappa: keep it fixed at this value."""
    s = r[:, :k].T @ x
    length = np.linalg.norm(s, axis=1)
    return {"mu": s / np.maximum(length, 1e-12)[:, None], "pi": r.mean(0),
            "kappa": vmf_kappa(length.sum() / r[:, :k].sum(), x.shape[1]) if kappa is None else kappa}


def fit_mixture(x, r, k, steps=200, tol=1e-6, kappa=None):
    """EM from the responsibilities r until the mean log-likelihood changes by less than tol. kappa: keep it fixed at this value."""
    p, last = mixture_m_step(x, r, k, kappa), -np.inf
    for _ in range(steps):
        r, ll = mixture_e_step(x, p)
        if abs(ll - last) < tol:
            break
        p, last = mixture_m_step(x, r, k, kappa), ll
    return p


def anneal_mixture(x, k, kappa, seed=0, stages=20, steps=10, noise=0.1):
    """Deterministic annealing: all centres start at the class mean plus noise (of length about 0.1); kappa rises geometrically from the value for
    a single group to the given one, with a few EM steps per stage; then fit_mixture."""
    m, d = x.mean(0), x.shape[1]
    start = np.linalg.norm(m)
    mu = l2norm(m / start + noise * np.random.default_rng(seed).normal(size=(k, d)) / np.sqrt(d))
    p = {"mu": mu, "pi": np.full(k, 1 / k), "kappa": vmf_kappa(start, d)}
    for stage in np.geomspace(p["kappa"], kappa, stages):
        p["kappa"] = stage
        for _ in range(steps):
            p = mixture_m_step(x, mixture_e_step(x, p)[0], k, stage)
    return fit_mixture(x, mixture_e_step(x, p)[0], k)


def soft_clusters(z, k, seed=0, soften=1.0, n_pcs=50):
    """(n, k) responsibilities of the mixture on z's top PCs (re-normalised), started from k-means. soften > 1: EM continues with kappa fixed at
    the fitted value / soften, so that images between groups are shared; 1 = the fitted mixture."""
    x = l2norm(cluster_space(z, np.zeros(len(z)), n_pcs, seed).astype(float))
    p = fit_mixture(x, np.eye(k)[cluster(x, k, seed)], k)
    if soften > 1:
        p["kappa"] /= soften
        p = fit_mixture(x, mixture_e_step(x, p)[0], k, kappa=p["kappa"])
    return mixture_e_step(x, p)[0]


def equal_spread(train, other):
    """Embeddings of the same images from several encoders, joined so that each encoder contributes the same spread: every part is divided by the
    RMS distance of its train rows to their mean (docs/EXPERIMENT_SECOND_ENCODER.md). train, other: lists of (n, d_e) arrays -> two (n, sum d_e) arrays."""
    scale = [np.sqrt(((t - t.mean(0)) ** 2).sum(1).mean()) for t in train]
    return tuple(np.hstack([p / s for p, s in zip(parts, scale)]) for parts in (train, other))


def merged_groups(fine, cluster):
    """Subclasses that a clustering merges. fine, cluster: (n,) of one coarse class, fine in 0..K-1. Returns (K,): the home cluster of each subclass
    (the one holding most of its images) if another subclass has the same home, else -1. Reads fine labels: diagnostic only."""
    m = np.zeros((fine.max() + 1, cluster.max() + 1), int)
    np.add.at(m, (fine, cluster), 1)
    home = m.argmax(1)
    return np.where(np.bincount(home, minlength=m.shape[1])[home] > 1, home, -1)
