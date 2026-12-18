"""ksub (known-K subclasses): geosub's residual head z = norm(f + g(f)) (lsgen/methods/geosub/model.py, imported unchanged) and K_c
prototypes per coarse class that are not learnable: k-means on the frozen train features of the class, then an EMA of the embeddings
softly assigned to them. K_c is the true number of subclasses, or a label-free K-hat (estimate_k). Prototypes are stored zero-padded as (n_coarse, K, d), K = max K_c; prototype g of class c exists iff g < K_c."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from lsgen.eval.clustering import eigengap_k, soft_clusters
from lsgen.methods.exemplar import chain_k
from lsgen.eval.representation import SIL_MIN, cluster_space, pooled_k, select_k, split_k, stability_k
from lsgen.methods.geosub.model import GeoSub
from lsgen.methods.sustain import sustain_k


def head(dim, hidden):
    """geosub's residual head (last layer zero-initialised: z = f before training), without its learnable prototypes."""
    return GeoSub(dim, hidden, torch.zeros(0, 0, dim))


def init_prototypes(f, coarse, k_c, seed, fit=None):
    """(n_coarse, K, d): L2-normalised centres of K_c = k_c[c] clusters of the features f (N, d) of each class c: k-means centroids (n_init 10),
    or, with fit (fit(z, k, seed) -> labels, e.g. diffusion maps from lsgen/eval/clustering.py, run on the class's PCA-50 as in R2), the mean
    of f over each cluster."""
    mu = torch.zeros(len(k_c), max(k_c), f.shape[1])
    for c, k in enumerate(k_c):
        x = f[coarse == c]
        if fit is None:
            centres = torch.from_numpy(KMeans(k, n_init=10, random_state=seed).fit(x.numpy()).cluster_centers_).float()
        else:
            labels = torch.from_numpy(fit(cluster_space(x.numpy(), np.zeros(len(x)), seed=seed), k, seed)).long()
            centres = torch.zeros(k, f.shape[1]).index_add_(0, labels, x) / torch.bincount(labels, minlength=k).clamp_min(1)[:, None]
        mu[c, :k] = F.normalize(centres, dim=1)
    return mu


def soft_prototypes(z, coarse, k_c, seed, soften=1.0):
    """init_prototypes with a soft mixture instead of k-means: the prototypes are the r-weighted means of z (normalised), r = soft_clusters of each
    class. Also returns r (N, K), zero-padded."""
    r = torch.zeros(len(z), max(k_c))
    for c, k in enumerate(k_c):
        r[coarse == c, :k] = torch.from_numpy(soft_clusters(z[coarse == c].numpy(), k, seed, soften)).float()
    return F.normalize((group_weights(r, coarse, len(k_c)).T @ z).view(len(k_c), max(k_c), -1), dim=2), r


CRITERIA = {"silhouette": select_k, "stability": stability_k, "eigengap": eigengap_k, "split": split_k, "chain": chain_k,
            "sustain": sustain_k}  # label-free K-hat rules, (z, k_max, seed, **params)


def estimate_k(f, coarse, n_coarse, k_max, seed, criterion="silhouette", pcs=50, **params):
    """(n_coarse,) label-free K-hat per class on the features f (N, d). Default: R2's estimator (select_k: silhouette sweep over 2..k_max,
    gap-statistic fallback) on the class's own PCA-50, as R2's "ACC K-hat" (lsgen/eval/representation.py); pcs None = the full L2-normalised
    features. criterion "pooled": one granularity for all classes (pooled_k) instead of one rule per class. Uses coarse labels only."""
    c = coarse.numpy()
    z = cluster_space(f.numpy(), c, pcs, seed)
    if criterion == "pooled":
        return torch.tensor(pooled_k([z[c == k] for k in range(n_coarse)], k_max, seed, **params))
    return torch.tensor([CRITERIA[criterion](z[c == k], k_max, seed, **params) for k in range(n_coarse)])


def oversplit_k(k_hat, alpha, n_c):
    """(n_coarse,) training K per class: ceil(alpha * K-hat), capped at the class size n_c. Under-estimating K merges subclasses in z,
    over-estimating is roughly harmless (docs/EXPERIMENT_KSUB.md, unknown K), so training errs high; alpha 1 = plug-in K-hat."""
    return torch.minimum(torch.ceil(alpha * k_hat.double()).long(), n_c)


def merge_clusters(x, labels, sil_min=SIL_MIN):
    """Label-free K after over-split training: repeatedly merge the closest pair of clusters (squared centroid distance) whose union shows
    no two-cluster structure, i.e. the silhouette of the pair's own split is below sil_min (R2's "no evidence of more than one cluster"
    level), until every pair passes. x (n, d) in the class's cluster space, labels (n,) -> (n,) labels 0..K'-1."""
    labels, kept = np.unique(labels, return_inverse=True)[1], set()  # kept: pairs that passed and are unchanged since
    while True:
        ids = np.unique(labels)
        cent = np.stack([x[labels == i].mean(0) for i in ids])
        d = ((cent[:, None] - cent[None]) ** 2).sum(-1)
        for _, i, j in sorted((d[a, b], ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))):
            if (i, j) in kept:
                continue
            m = (labels == i) | (labels == j)
            if min((labels == i).sum(), (labels == j).sum()) < 2 or silhouette_score(x[m], labels[m]) < sil_min:
                labels[labels == j] = i
                kept = {p for p in kept if i not in p and j not in p}
                break
            kept.add((i, j))
        else:
            return np.unique(labels, return_inverse=True)[1]


def merge_prototypes(z, coarse, mu, k_c, seed):
    """Merge readout: per class, each train embedding z (N, d) goes to its nearest of the k_c[c] trained prototypes mu, and the clusters are
    merged by merge_clusters on the class's PCA-50 (as estimate_k). Returns the merged K per class and the merged prototypes (normalised
    cluster means of z), padded as init_prototypes."""
    labels, c = soft_assign(z, coarse, mu, k_c).argmax(1).numpy(), coarse.numpy()
    merged = [merge_clusters(cluster_space(z[c == k].numpy(), np.zeros((c == k).sum()), seed=seed), labels[c == k]) for k in range(len(k_c))]
    k_new = [int(m.max()) + 1 for m in merged]
    out = torch.zeros(len(k_c), max(k_new), z.shape[1])
    for k, m in enumerate(merged):
        out[k, :k_new[k]] = F.normalize(torch.zeros(k_new[k], z.shape[1]).index_add_(0, torch.from_numpy(m), z[coarse == k]), dim=1)
    return torch.tensor(k_new), out


def soft_assign(z, coarse, mu, k_c, tau_a=0.05):
    """(B, K) r_i = softmax_g cos(z_i, mu_{c_i, g}) / tau_a over the K_c prototypes of the image's own class; 0 on the padding."""
    cos = torch.einsum("bd,bkd->bk", z, mu[coarse])
    pad = torch.arange(mu.shape[1], device=z.device)[None] >= k_c[coarse][:, None]
    return (cos / tau_a).masked_fill(pad, float("-inf")).softmax(1)


def assignment_ari(z, f, coarse, mu, mu0, k_c, seed):
    """Prototype-staleness diagnostic: per coarse class, the ARI between the current assignments (z to the EMA prototypes mu) and (a) a fresh
    k-means on z (init_prototypes, same seed), (b) the initial k-means on f (f to mu0). Returns (ari_fresh, ari_init), each (n_coarse,), NaN where K_c = 1."""
    cur = soft_assign(z, coarse, mu, k_c).argmax(1).cpu().numpy()
    fresh_mu = init_prototypes(z.cpu(), coarse.cpu(), k_c.tolist(), seed).to(z.device)
    fresh = soft_assign(z, coarse, fresh_mu, k_c).argmax(1).cpu().numpy()
    init = soft_assign(f, coarse, mu0, k_c).argmax(1).cpu().numpy()
    c = coarse.cpu().numpy()
    return tuple(np.array([adjusted_rand_score(cur[c == k], ref[c == k]) if k_c[k] > 1 else np.nan for k in range(len(k_c))])
                 for ref in (fresh, init))


def assignment_entropy(z, coarse, mu, k_c, tau_a):
    """(n_coarse,) mean over the class's images of the entropy of r_i (soft_assign at tau_a) divided by log K_c: 0 = hard, 1 = uniform; NaN where K_c = 1."""
    r = soft_assign(z, coarse, mu, k_c, tau_a)
    h = -(r * r.clamp_min(1e-12).log()).sum(1)
    return np.array([(h[coarse == k].mean() / np.log(k_c[k].item())).item() if k_c[k] > 1 else np.nan for k in range(len(k_c))])


def group_weights(r, coarse, n_coarse):
    """(B, n_coarse * K) weight of each image in each (class c, prototype g) group, column c * K + g: r_ig in its own class, 0 elsewhere."""
    return (F.one_hot(coarse, n_coarse)[:, :, None] * r[:, None, :]).flatten(1)


@torch.no_grad()
def ema_update(mu, z, coarse, r, momentum=0.99):
    """In place: every prototype with weight in the batch moves towards the r-weighted mean of the batch embeddings, then is re-normalised."""
    a = group_weights(r, coarse, len(mu))
    w, flat = a.sum(0), mu.view(-1, mu.shape[2])
    hit = w > 0
    flat[hit] = F.normalize(momentum * flat[hit] + (1 - momentum) * (a.T[hit] @ z) / w[hit, None], dim=1)


def prototype_totals(z, coarse, mu, k_c, per_class, r=None):
    """(n_coarse, K, d) start of mass_update's running totals: each prototype's sum of the train z nearest to it (or weighted by r, (N, K)), scaled
    to what a batch with per_class images of the class holds on average."""
    r = F.one_hot(soft_assign(z, coarse, mu, k_c).argmax(1), mu.shape[1]).to(z.dtype) if r is None else r
    share = per_class / torch.bincount(coarse, minlength=len(mu)).clamp_min(1)
    return (group_weights(r, coarse, len(mu)).T @ z).view_as(mu) * share[:, None, None]


@torch.no_grad()
def mass_update(mu, total, z, coarse, r, momentum=0.99):
    """In place, instead of ema_update: total_g <- m total_g + (1 - m) sum_i r_ig z_i and mu_g = total_g / |total_g|, for the classes in the batch.
    A prototype moves in proportion to the weight of its images, and stays put without any (docs/EXPERIMENT_SOFT.md, M1)."""
    c = coarse.unique()
    batch = (group_weights(r, coarse, len(mu)).T @ z).view_as(mu)
    total[c] = momentum * total[c] + (1 - momentum) * batch[c]
    mu[c] = F.normalize(total[c], dim=2)
