"""ksub loss terms on one batch: embeddings z (B, d), frozen L2-normalised features f (B, d), coarse labels (B,) and soft assignments
r (B, K) to the prototypes of each image's own class (soft_assign, no gradient). A weight of 0 switches a term off."""
import torch
import torch.nn.functional as F

from lsgen.methods.repr.ksub.model import group_weights
from lsgen.methods.repr.losses import supcon_loss

TERMS = ("coarse", "sub", "var")


def same_class(coarse):
    """(B, B) True for pairs j != i with the same coarse label."""
    return (coarse[:, None] == coarse[None, :]) & ~torch.eye(len(coarse), dtype=torch.bool, device=coarse.device)


def pair_weights(r, coarse):
    """(B, B) w_ij = r_i . r_j for pairs of the same coarse class, 0 for the others (and for i = j)."""
    return (r @ r.T) * same_class(coarse)


def pair_loss(z, coarse, w, tau=0.1):
    """Soft within-class contrastive: mean_i -sum_j w_ij log softmax_j(z_i . z_j / tau) / sum_j w_ij, the softmax over the other images of
    i's class. Pairs with a high weight w (B, B) are pulled together, the others of the class pushed apart; other classes are not involved."""
    cand = same_class(coarse)
    log_p = (z @ z.T / tau).masked_fill(~cand, float("-inf")).log_softmax(1).masked_fill(~cand, 0)
    keep = w.sum(1) > 0
    return -((w * log_p).sum(1)[keep] / w.sum(1)[keep]).mean() if keep.any() else z.new_zeros(())


def sub_loss(z, coarse, r, tau=0.1):
    """pair_loss with ksub's weights w_ij = r_i . r_j: same-subclass pairs are pulled together."""
    return pair_loss(z, coarse, pair_weights(r, coarse), tau)


def trace_cov(x, a):
    """(G,) trace of the a-weighted covariance of x (B, d) for each column of a (B, G): sum_i a_i ||x_i - mean||^2 / sum_i a_i."""
    w = a.sum(0)
    mean = a.T @ x / w[:, None]
    return a.T @ (x * x).sum(1) / w - (mean * mean).sum(1)


def var_loss(z, f, coarse, r, floor=1.0):
    """Within-subclass variance floor: per (class, prototype) group with sum_i r_ig >= 2, relu(floor - tr Cov_r(z) / tr Cov_r(f)) with the
    same images and weights, averaged over groups. Zero while z keeps at least `floor` times the frozen spread of every soft subclass."""
    a = group_weights(r, coarse, int(coarse.max()) + 1)
    return variance_floor(z, f, a[:, a.sum(0) >= 2], floor)


def variance_floor(z, f, a, floor=1.0):
    """Mean over the groups (columns of a (B, G), image weights) of relu(floor - tr Cov_a(z) / tr Cov_a(f)); 0 without groups."""
    if not a.shape[1]:
        return z.new_zeros(())
    return F.relu(floor - trace_cov(z, a) / trace_cov(f, a).clamp_min(1e-8)).mean()


def batch_weights(sims, position, coarse, idx):
    """(B, B) pair weights of the images idx: sims[c] is the similarity matrix of class c, position[i] image i's row in it; 0 across classes."""
    w = torch.zeros(len(idx), len(idx), device=idx.device)
    for c in coarse[idx].unique():
        b = torch.nonzero(coarse[idx] == c).squeeze(1)
        p = position[idx[b]]
        w[b[:, None], b] = sims[c][p[:, None], p]
    return w


def exemplar_loss(z, f, coarse, w, weights, tau=0.1, temperature=0.1):
    """ksub_loss without prototypes or K (docs/EXPERIMENT_EXEMPLAR.md, M2): the pair weights w (B, B) are given, 0 across classes and on the
    diagonal. L_var has one group per anchor, the images weighted by its row of w, if their effective number (sum w)^2 / sum w^2 is >= 2."""
    a = w.T
    a = a[:, a.sum(0) ** 2 >= 2 * (a ** 2).sum(0).clamp_min(1e-12)]
    terms = {"coarse": supcon_loss(z, coarse, temperature), "sub": pair_loss(z, coarse, w, tau), "var": variance_floor(z, f, a)}
    return sum(weights[k] * v for k, v in terms.items()), terms


def ksub_loss(z, f, coarse, r, weights, tau=0.1, temperature=0.1):
    """L = sum of w * term over the terms with a non-zero weight (weights: {term: w}, plus an optional var_floor for L_var, default 1);
    also returns the unweighted terms for logging. L_coarse is SupCon on the coarse labels at `temperature`, L_sub uses `tau`."""
    terms = {"coarse": lambda: supcon_loss(z, coarse, temperature),
             "sub": lambda: sub_loss(z, coarse, r, tau),
             "var": lambda: var_loss(z, f, coarse, r, weights.get("var_floor", 1.0))}
    terms = {k: terms[k]() for k in TERMS if weights.get(k, 0)}
    return sum(weights[k] * v for k, v in terms.items()), terms


def trains(weights):
    """Whether a method has a loss term to train; without one (e.g. "frozen"), z = f and only the readout runs."""
    return any(weights.get(k, 0) for k in TERMS)
