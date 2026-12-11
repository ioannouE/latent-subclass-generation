"""Same-subclass retrieval within a coarse class (docs/EXPERIMENT_EXEMPLAR.md): a K-free score for any similarity between images. Fine labels
are used here only to score."""
import numpy as np


def retrieval_scores(score, tie, rel):
    """Per query (row), gallery images ranked by descending score, ties by descending tie; rel = the image has the query's subclass. Returns
    (Q,) arrays: ap (average precision over the whole gallery; its mean is mAP), p5 (precision of the top 5) and recall30 (share of the
    query's subclass found in the top 30). NaN for queries without a same-subclass gallery image."""
    r = np.take_along_axis(rel, np.lexsort((-tie, -score)), 1).astype(float)
    n = r.sum(1)
    n[n == 0] = np.nan
    precision = r.cumsum(1) / np.arange(1, r.shape[1] + 1)
    return {"ap": (precision * r).sum(1) / n, "p5": np.where(np.isnan(n), np.nan, r[:, :5].mean(1)), "recall30": r[:, :30].sum(1) / n}
