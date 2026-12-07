"""Coarse-contrastive spectrum (docs/EXPERIMENT_CSPEC.md, step 2): contrastive PCA of each coarse class against the pooled
within-class covariance of the other coarse classes. Closed form, coarse labels only."""
import numpy as np


def class_stats(x, coarse):
    """{c: (n_c, mu_c, S_c)}: size, mean and covariance (ddof=0) of every coarse class."""
    return {c: (len(xc), xc.mean(0), np.cov(xc, rowvar=False, bias=True)) for c in np.unique(coarse) for xc in [x[coarse == c]]}


def background_cov(stats, c):
    """S_bg(c): size-weighted mean of the covariances of every class but c, each centred on its own mean."""
    others = [s for k, s in stats.items() if k != c]
    return sum(n * s for n, _, s in others) / sum(n for n, _, _ in others)


def whitening(s_bg, gamma):
    """W = (S_bg + gamma * s * I)^(-1/2) with s = tr(S_bg) / D; gamma = inf gives W = I, the frozen features."""
    if np.isinf(gamma):
        return np.eye(len(s_bg))
    w, u = np.linalg.eigh(s_bg + gamma * np.trace(s_bg) / len(s_bg) * np.eye(len(s_bg)))
    return (u / np.sqrt(w)) @ u.T


def contrastive_directions(s_c, s_bg, gamma, m):
    """Top-m eigenpairs of W S_c W. Returns (P, lam), P = W V_m (D x m), so that z = (f - mu_c) @ P."""
    W = whitening(s_bg, gamma)
    lam, v = np.linalg.eigh(W @ s_c @ W)
    top = np.argsort(lam)[::-1][:m]
    return W @ v[:, top], lam[top]


def cspec_embed(x_fit, c_fit, x, c, gamma, m=50):
    """z of the rows of x (each by its coarse label c) with every class's directions fitted on (x_fit, c_fit).
    Returns z (len(x) x m) and {class: lam}."""
    stats = class_stats(x_fit, c_fit)
    z, lams = np.zeros((len(x), m)), {}
    for k, (_, mu, s_c) in stats.items():
        p, lams[k] = contrastive_directions(s_c, background_cov(stats, k), gamma, m)
        z[c == k] = (x[c == k] - mu) @ p
    return z, lams
