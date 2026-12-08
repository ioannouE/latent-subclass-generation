"""Scoring of a re-ranking of each image's frozen-DINO candidate neighbours within its coarse class (docs/EXPERIMENT_PATCHMATCH.md).
All inputs are (n_anchors, K) arrays over the K candidates of each anchor, so `stats.bootstrap` can resample anchors. Fine labels, make and
model names are used here only to score."""
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics import roc_auc_score

from lsgen.eval.clustering import graph_diffusion_fit, neighbour_graph
from lsgen.eval.representation import hungarian_acc

SAME, YEAR, SAME_MAKE, OTHER_MAKE = 0, 1, 2, 3  # candidate relation to the anchor


def relation(fine, model, make, anchors, cand):
    """(n, K) relation codes: SAME subclass; YEAR = same make-model, other year (other subclass); SAME_MAKE = same make, other model;
    OTHER_MAKE. fine / model / make are per-image arrays, anchors (n,) and cand (n, K) global indices."""
    a, c = anchors[:, None], cand
    return np.select([fine[c] == fine[a], model[c] == model[a], make[c] == make[a]], [SAME, YEAR, SAME_MAKE], OTHER_MAKE)


def ranks(score):
    """(n, K) position of each candidate when its row is sorted by descending score (0 = first, ties by column order)."""
    return np.argsort(np.argsort(-score, 1, kind="stable"), 1, kind="stable")


def borda(base, score):
    """Parameter-free fusion: candidates ordered by rank under base + rank under score, ties broken by base. Higher = better."""
    rb = ranks(base)
    return -(rb + ranks(score)) - 1e-3 * rb


def precision_at(score, rel, n=5):
    """Mean share of each anchor's n top-scored candidates that have its subclass."""
    top = np.argsort(-score, 1, kind="stable")[:, :n]
    return float((np.take_along_axis(rel, top, 1) == SAME).mean())


def auroc(score, pos, neg):
    """AUROC of score for pos vs neg candidate pairs (boolean (n, K) masks); NaN if either set is empty."""
    if not pos.any() or not neg.any():
        return np.nan
    return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]]))


def rerank_metrics(scores, rel, same_view, n=5):
    """{metric: value} for {name: (n_anchors, K) score} on the anchors given. Per score: p@n, AUROC same vs different subclass, and
    AUROC of same subclass against each kind of sibling (other year, same make, other make) and within same-view / cross-view pairs
    (same_view: the view proxy of the pair agrees). Also the p@n of a perfect re-ranking of the candidates (the ceiling)."""
    pos = rel == SAME
    out = {f"p{n}_ceiling": float((np.minimum(pos.sum(1), n) / n).mean())}
    for name, s in scores.items():
        out[f"p{n}_{name}"] = precision_at(s, rel, n)
        out[f"auroc_{name}"] = auroc(s, pos, ~pos)
        for code, kind in ((YEAR, "year"), (SAME_MAKE, "same_make"), (OTHER_MAKE, "other_make")):
            out[f"auroc_{kind}_{name}"] = auroc(s, pos, rel == code)
        out[f"auroc_same_view_{name}"] = auroc(s, pos & same_view, ~pos & same_view)
        out[f"auroc_cross_view_{name}"] = auroc(s, pos & ~same_view, ~pos & ~same_view)
    return out


def neighbour_errors(rel, same_view, n_same, n_same_cross, n=5):
    """Diagnostic of the base ranking (candidates in base order, column 0 first). What are the wrong neighbours among the top n
    (shares of YEAR / SAME_MAKE / OTHER_MAKE, and of those, the share in the same view), and what is missed: n_same (n_anchors,) the
    anchor's same-subclass images in its class, n_same_cross those in the other view; the K candidates hold rel == SAME of them."""
    top, view = rel[:, :n], same_view[:, :n]
    wrong = top != SAME
    found, found_cross = (rel == SAME).sum(1), ((rel == SAME) & ~same_view).sum(1)
    missed, missed_cross = n_same - found, n_same_cross - found_cross
    out = {f"p{n}": float((~wrong).mean()), f"p{n}_ceiling": float((np.minimum(found, n) / n).mean()),
           "candidate_recall": float(found.sum() / max(n_same.sum(), 1)),
           "cross_view_share_found": float(found_cross.sum() / max(found.sum(), 1)),
           "cross_view_share_missed": float(missed_cross.sum() / max(missed.sum(), 1))}
    for code, kind in ((YEAR, "year"), (SAME_MAKE, "same_make"), (OTHER_MAKE, "other_make")):
        out[f"wrong_{kind}"] = float((top == code).sum() / max(wrong.sum(), 1))
        out[f"wrong_{kind}_same_view"] = float(((top == code) & view).sum() / max(wrong.sum(), 1))
    return out


def graph_clustering(dist, score, cand, fine, n_graph, seeds):
    """Diffusion-map clustering (oracle K = the number of subclasses present) of one coarse class on the graph that links each image to
    its n_graph best candidates under score; edge weights from the DINO distances dist (self-tuning, as knn_graph). dist, score, cand are
    (n, K) with cand local indices. Returns {acc, nmi, ari} averaged over seeds."""
    top = np.argsort(-score, 1, kind="stable")[:, :n_graph]
    a = neighbour_graph(np.take_along_axis(dist, top, 1), np.take_along_axis(cand, top, 1))
    k = len(np.unique(fine))
    fits = [graph_diffusion_fit(a, k, s) for s in seeds]
    return {"acc": np.mean([hungarian_acc(fine, c) for c in fits]), "nmi": np.mean([nmi(fine, c) for c in fits]),
            "ari": np.mean([ari(fine, c) for c in fits])}
