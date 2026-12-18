"""Representation metrics R1-R5 (docs/METRICS.md). Embeddings are L2-normalised first.

Per-image quantities (kNN / probe / recall@1 correctness) are bootstrapped with stats.bootstrap_table; the others are
`metric(idx)` closures for stats.bootstrap, where idx are global image indices of one make.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import anderson
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

K_MAX = 60      # K-hat search range; above the largest K_c of every benchmark (50, Cars maskcon_new) so that K can also be over-estimated (25 until 18 Dec 2026)
SIL_MIN = 0.10  # best silhouette below this -> K-hat falls back to the gap statistic (fixed, not tuned)
AD_CRIT = 1.8692  # G-means' Anderson-Darling critical value for the corrected A*^2 at alpha = 1e-4 (Hamerly & Elkan 2003)


def l2norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---- R1 and within-make probes: per-image correctness vectors
def knn_correct(train_x, train_y, test_x, test_y, k=20):
    return KNeighborsClassifier(k).fit(l2norm(train_x), train_y).predict(l2norm(test_x)) == np.asarray(test_y)


def knn_accuracy(train_x, train_y, test_x, test_y, k=20):
    return knn_correct(train_x, train_y, test_x, test_y, k).mean()


def probe_correct(train_x, train_y, test_x, test_y, C=10.0):
    """Multinomial logistic-regression probe (fixed C), fit on train embeddings."""
    return LogisticRegression(C=C, max_iter=500).fit(l2norm(train_x), train_y).predict(l2norm(test_x)) == np.asarray(test_y)


def recall1_correct(x, fine):
    """Within-make Recall@1 (MaskCon protocol): is the nearest other image of the same make of the same fine class?
    x: embeddings of one make."""
    s = l2norm(x) @ l2norm(x).T
    np.fill_diagonal(s, -np.inf)
    return fine[s.argmax(1)] == fine


def recall_hits(x, labels, ks=(1, 2, 5, 10), chunk=1000):
    """Per image and K: is a same-label image among its K nearest other images (cosine)? {k: bool array}."""
    x, labels, hits = l2norm(x), np.asarray(labels), {k: np.zeros(len(x), bool) for k in ks}
    for a in range(0, len(x), chunk):
        s = x[a:a + chunk] @ x.T
        s[np.arange(len(s)), np.arange(a, a + len(s))] = -np.inf
        top = np.argsort(-s, axis=1)[:, :max(ks)]
        same = labels[top] == labels[a:a + chunk, None]
        for k in ks:
            hits[k][a:a + chunk] = same[:, :k].any(1)
    return hits


def recall_at_k(x, labels, ks=(1, 2, 5, 10), chunk=1000):
    """Global Recall@K as in the MaskCon paper: fraction of images with at least one same-label image among their K nearest
    other images (cosine). {k: recall}."""
    return {k: h.mean() for k, h in recall_hits(x, labels, ks, chunk).items()}


# ---- R2 / R5: clustering
def cluster_space(x, make, n=50, seed=0):
    """Rows of each make projected on that make's own top-n PCs (L2-normalised input); clustering runs here.
    n=None: the L2-normalised embedding itself, no projection."""
    if n is None:
        return l2norm(x).astype(np.float32)
    z = np.zeros((len(x), n), np.float32)
    for c in np.unique(make):
        m = make == c
        p = PCA(min(n, m.sum() - 1, x.shape[1]), random_state=seed).fit_transform(l2norm(x[m]))
        z[np.ix_(m, np.arange(p.shape[1]))] = p
    return z


def cluster(z, k, seed=0, n_init=10):
    return KMeans(k, n_init=n_init, random_state=seed).fit_predict(z)


def hungarian_correct(y, c):
    """Per image: is it in the cluster matched to its class, under the best one-to-one matching of clusters to classes? bool array."""
    y, c = np.unique(y, return_inverse=True)[1], np.unique(c, return_inverse=True)[1]
    m = np.zeros((y.max() + 1, c.max() + 1), int)
    np.add.at(m, (y, c), 1)
    matched = np.zeros_like(m, bool)
    matched[linear_sum_assignment(-m)] = True
    return matched[y, c]


def hungarian_acc(y, c):
    """Clustering accuracy under the best one-to-one matching of clusters to classes."""
    return hungarian_correct(y, c).mean()


def error_shares(y, c):
    """Where the images that hungarian_acc counts as wrong are, as shares of all images: "no_cluster" = their class is the majority of no cluster,
    "surplus" = in a second cluster of their own class (the class is split), "other" = in another class's cluster although theirs has one."""
    y, c = np.unique(y, return_inverse=True)[1], np.unique(c, return_inverse=True)[1]
    m = np.zeros((y.max() + 1, c.max() + 1), int)
    np.add.at(m, (y, c), 1)
    matched = np.zeros_like(m, bool)
    matched[linear_sum_assignment(-m)] = True
    majority = np.zeros_like(matched)
    majority[m.argmax(0), np.arange(m.shape[1])] = True
    owned = majority.any(1, keepdims=True)
    wrong = {"no_cluster": ~matched & ~owned, "surplus": ~matched & majority, "other": ~matched & ~majority & owned}
    return {k: m[w].sum() / len(y) for k, w in wrong.items()}


def gap_k(z, k_max=K_MAX, seed=0, n_ref=10):
    """Gap statistic (Tibshirani et al.), uniform reference in the data's bounding box; smallest K with
    gap(K) >= gap(K+1) - s(K+1). Can return 1."""
    rng, ks = np.random.default_rng(seed), range(1, min(k_max, len(z) - 1) + 1)
    logw = lambda a, k: np.log(KMeans(k, n_init=3, random_state=seed).fit(a).inertia_)  # noqa: E731
    ref = np.array([[logw(rng.uniform(z.min(0), z.max(0), z.shape), k) for k in ks] for _ in range(n_ref)])
    gap, s = ref.mean(0) - np.array([logw(z, k) for k in ks]), ref.std(0) * np.sqrt(1 + 1 / n_ref)
    return next((i + 1 for i in range(len(gap) - 1) if gap[i] >= gap[i + 1] - s[i + 1]), len(gap))


def silhouette_curve(z, k_max=K_MAX, seed=0):
    """(K, silhouette of k-means with K clusters) for K = 2..k_max (silhouette is undefined at K = 1)."""
    ks = np.arange(2, min(k_max, len(z) - 1) + 1)
    return ks, np.array([silhouette_score(z, cluster(z, k, seed, n_init=3)) for k in ks])


def select_k(z, k_max=K_MAX, seed=0, tol=0.0):
    """Label-free K-hat: silhouette sweep over K = 2..k_max; the gap statistic, which can return 1, decides if the best silhouette < SIL_MIN,
    i.e. when there is no evidence of more than one cluster. tol > 0 biases K-hat upwards: the largest K whose silhouette is
    >= (1 - tol) x the best (under-estimating K is the costlier error for ksub)."""
    ks, sil = silhouette_curve(z, k_max, seed)
    if sil.max() < SIL_MIN:
        return gap_k(z, k_max, seed)
    return int(ks[np.flatnonzero(sil >= (1 - tol) * sil.max())[-1]] if tol else ks[sil.argmax()])


def pooled_k(zs, k_max=K_MAX, seed=0, tol=None):
    """Label-free K-hat of all coarse classes at once, with one granularity for the dataset (docs/EXPERIMENT_KSUB.md, "Pooled K-hat"). zs: the
    classes' cluster spaces. m = the median over classes of the images per cluster n_c / K-hat_c at select_k's K-hat. tol None: K_c =
    round(n_c / m). tol: per class, the K closest to n_c / m among those whose silhouette is >= (1 - tol) x the class's best; a class
    without evidence of more than one cluster (best silhouette < SIL_MIN) keeps its own K-hat. Assumes subclasses of similar size."""
    curves = [silhouette_curve(z, k_max, seed) for z in zs]
    own = np.array([ks[sil.argmax()] if sil.max() >= SIL_MIN else gap_k(z, k_max, seed) for z, (ks, sil) in zip(zs, curves)])
    n = np.array([len(z) for z in zs])
    target = n / np.median(n / own)
    if tol is None:
        return np.maximum(1, np.rint(target)).astype(int)
    ok = [ks[sil >= (1 - tol) * sil.max()] for ks, sil in curves]
    return np.array([a[np.abs(a - t).argmin()] if sil.max() >= SIL_MIN else k for a, t, k, (_, sil) in zip(ok, target, own, curves)])


def stability_k(z, k_max=K_MAX, seed=0, n_splits=10):
    """Label-free K-hat by normalised subsample stability (Lange et al. 2004), K = 2..k_max. Per K and split: k-means on two disjoint halves
    A and B, B labelled by its own clustering and by A's nearest centroid; instability = 1 - Hungarian agreement of the two labellings,
    averaged over splits and divided by the same quantity for two uniform random K-labellings of B (which grows with K). Argmin."""
    rng = np.random.default_rng(seed)
    ks = list(range(2, min(k_max, len(z) // 2 - 1) + 1))
    halves = [np.array_split(rng.permutation(len(z)), 2) for _ in range(n_splits)]
    score = []
    for k in ks:
        d = np.mean([1 - hungarian_acc(cluster(z[b], k, seed, n_init=3), KMeans(k, n_init=3, random_state=seed).fit(z[a]).predict(z[b]))
                     for a, b in halves])
        d_rand = np.mean([1 - hungarian_acc(rng.integers(k, size=len(b)), rng.integers(k, size=len(b))) for _, b in halves])
        score.append(d / d_rand)
    return ks[int(np.argmin(score))]


def two_groups(p, test="ad"):
    """Split test on a 1-D projection p: "ad" = G-means' Anderson-Darling test, p is not one Gaussian (corrected A*^2 > AD_CRIT);
    "bic" = a two-component Gaussian mixture has a lower BIC than one Gaussian."""
    if test == "ad":
        n = len(p)
        return anderson((p - p.mean()) / p.std()).statistic * (1 + 4 / n - 25 / n ** 2) > AD_CRIT
    q = p[:, None].astype(np.float64)
    return GaussianMixture(2, n_init=3, random_state=0).fit(q).bic(q) < GaussianMixture(1).fit(q).bic(q)


def split_k(z, k_max=K_MAX, seed=0, test="ad", min_size=10, n_test=None):
    """Label-free K-hat by recursive bisection with a split test (G-means, Hamerly & Elkan 2003, bisecting form; the "split only with
    evidence" rule of single-cell sub-clustering). Starting from one cluster, each cluster is cut in two by 2-means and kept split if both
    halves have >= min_size points and the points project on the axis joining the two centres as two groups (two_groups). Sample splitting
    against double dipping: the axis is fitted on a random half of the cluster and tested on the other half (testing on the points that chose
    the axis splits even a single Gaussian); on a random subset of n_test of them if set, so the test's power does not grow with the class
    size. Ends when no cluster splits, or at k_max."""
    rng = np.random.default_rng(seed)
    todo, k = [np.arange(len(z))], 1
    while todo and k < k_max:
        idx = todo.pop(0)
        if len(idx) < 4 * min_size:
            continue
        fit, held = np.array_split(rng.permutation(idx), 2)
        km = KMeans(2, n_init=3, random_state=seed).fit(z[fit])
        lab = km.predict(z[idx])
        if np.bincount(lab, minlength=2).min() < min_size:
            continue
        if n_test and len(held) > n_test:
            held = rng.choice(held, n_test, replace=False)
        if two_groups(z[held] @ (km.cluster_centers_[0] - km.cluster_centers_[1]), test):
            todo += [idx[lab == 0], idx[lab == 1]]
            k += 1
    return k


def kmeans_fit(z, k=None, seed=0):
    """R2's default clustering: k-means with k clusters, or with the label-free K-hat (select_k) if k is None."""
    return cluster(z, select_k(z, seed=seed) if k is None else k, seed)


def r2_metric(z, make, fine, k_of_make, seed=0, label_free=False, fit=kmeans_fit):
    """Per make (K_c >= 2): ACC / NMI / ARI of fit(z, k, seed) (k-means, or lsgen/eval/clustering.py) with the oracle K = K_c ("uses K"),
    or with its label-free K-hat (the number of clusters, also returned as "khat", and |K-hat - K_c| as "khat_err"). K-hat is unreliable on bootstrap resamples: bootstrap
    it with `subsample`."""
    def metric(idx):
        zz, y, k_c = z[idx], fine[idx], k_of_make[make[idx[0]]]
        c = fit(zz, None if label_free else k_c, seed)
        k = len(np.unique(c))
        return {"acc": hungarian_acc(y, c), "nmi": nmi(y, c), "ari": ari(y, c)} | ({"khat": k, "khat_err": abs(k - k_c)} if label_free else {})
    return metric


def union_clusters(z, groups, k_of_make, seed=0, fit=kmeans_fit):
    """One labelling of all images from R2's per-make oracle-K clusterings (a make with one subclass is one cluster)."""
    c, offset = np.zeros(len(z), int), 0
    for g, idx in groups.items():
        if k_of_make[g] >= 2:
            c[idx] = fit(z[idx], k_of_make[g], seed)
        c[idx] += offset
        offset = c[idx].max() + 1
    return c


def ari_metric(fine, clusterings):
    """metric(idx) for stats.bootstrap: ARI between the fine labels and each fixed clustering ({name: labels of all images}) on the images idx."""
    return lambda idx: {f"ari_{name}": ari(fine[idx], c[idx]) for name, c in clusterings.items()}


def assignment_metric(fine, assign, assign_flip):
    """Per make: ACC / NMI / ARI of a method's own cluster assignment (its own K, e.g. geosub prototypes) against the fine classes,
    and flip_ari = ARI between the assignments of the images and of their mirror images (label-free consistency check)."""
    def metric(idx):
        y, c = fine[idx], assign[idx]
        return {"acc": hungarian_acc(y, c), "nmi": nmi(y, c), "ari": ari(y, c), "flip_ari": ari(c, assign_flip[idx])}
    return metric


def r5_make(z, k, seed=0, n_seeds=3, n_boot=20, fit=kmeans_fit):
    """Stability of the oracle-K clustering of one make: ARI between runs with different seeds, and between the full-data
    clustering and clusterings fitted on bootstrap resamples. k-means fits are applied to all points; a graph method has no
    out-of-sample assignment, so it is fitted on the distinct images of the resample and compared on those. Lists of ARI values."""
    labs = [fit(z, k, seed + s) for s in range(n_seeds)]
    rng = np.random.default_rng(seed)
    boot = []
    for b in range(n_boot):
        i = rng.integers(0, len(z), len(z))
        if fit is kmeans_fit:
            boot.append(ari(labs[0], KMeans(k, n_init=10, random_state=seed + b).fit(z[i]).predict(z)))
        else:
            i = np.unique(i)
            boot.append(ari(labs[0][i], fit(z[i], k, seed + b)))
    return {"ari_seeds": [ari(a, b) for a, b in itertools.combinations(labs, 2)], "ari_boot": boot}


def khat_error(z, k_c=1, fit=kmeans_fit):
    """K-hat minus the true number of classes (use on K_c = 1 makes: an over-fragmenting method has error > 0)."""
    return len(np.unique(fit(z, None))) - k_c


# ---- R3: hierarchy geometry
def distance_matrix(x):
    """Squared distances between L2-normalised embeddings, NaN diagonal (self-pairs excluded)."""
    x = l2norm(x.astype(np.float32))
    d = 2 - 2 * x @ x.T
    np.fill_diagonal(d, np.nan)
    return d


def r3_metric(d, make, fine):
    """d0 same fine class, d1 same make other fine class, d2 other make (mean squared distance), their ratios and the
    indicators of Eq. (1) d0 < d1 and Eq. (2) d1 < d2, for the make of the given rows (rows may repeat)."""
    def metric(rows):
        a, c = d[rows], make[rows[0]]
        same_make = np.broadcast_to((make == c)[None, :], a.shape)
        same_fine = fine[rows][:, None] == fine[None, :]
        pick = lambda m: np.nanmean(a[m]) if np.isfinite(a[m]).any() else np.nan  # noqa: E731
        d0, d1, d2 = pick(same_fine), pick(same_make & ~same_fine), pick(~same_make)
        ok = np.isfinite(d1)
        return {"d0": d0, "d1": d1, "d2": d2, "d0/d1": d0 / d1, "d1/d2": d1 / d2,
                "eq1": float(d0 < d1) if ok else np.nan, "eq2": float(d1 < d2) if ok else np.nan}
    return metric


def deltas_per_make(x, make, fine):
    f = r3_metric(distance_matrix(x), make, fine)
    rows = []
    for c in np.unique(make):
        r = np.flatnonzero(make == c)
        rows.append({"make_id": c, "n": len(r), "K_c": len(np.unique(fine[r])), **{k: v for k, v in f(r).items() if k in ("d0", "d1", "d2")}})
    return pd.DataFrame(rows)


# ---- R4: within-subclass variation
def trace_cov(x):
    return np.var(x, axis=0, ddof=1).sum()


def participation_ratio(x):
    """Effective rank (sum lambda)^2 / sum lambda^2 of the covariance spectrum; NaN if all points coincide."""
    s = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    return s.sum() ** 2 / (s ** 2).sum() if s.sum() > 0 else np.nan


def r4_metric(x, fine, min_n=3):
    """var_ratio: within-subclass trace-cov (size-weighted over subclasses) / trace-cov of the whole make;
    pr_subclass: mean participation ratio of the subclasses (degenerate ones are ignored). x must be L2-normalised."""
    def metric(rows):
        xs, ys = x[rows], fine[rows]
        subs = [xs[ys == s] for s in np.unique(ys) if (ys == s).sum() >= min_n]
        w, pr = np.array([len(s) for s in subs]), np.array([participation_ratio(s) for s in subs])
        return {"var_ratio": (w * [trace_cov(s) for s in subs]).sum() / w.sum() / trace_cov(xs),
                "pr_subclass": pr[~np.isnan(pr)].mean() if (~np.isnan(pr)).any() else np.nan}
    return metric
