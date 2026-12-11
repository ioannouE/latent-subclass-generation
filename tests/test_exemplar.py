"""Exemplar similarities (lsgen/methods/exemplar.py) and same-subclass retrieval (lsgen/eval/retrieval.py)."""
import numpy as np
from sklearn.metrics import average_precision_score

from lsgen.eval.clustering import knn_graph
from lsgen.eval.retrieval import retrieval_scores
from lsgen.methods.exemplar import chained, self_tuned


def arcs(n):
    """Two long arcs on the unit sphere, 20 degrees of latitude apart: an arc's far end is further away than the other arc."""
    lon, lat = np.tile(np.linspace(0, np.pi / 2, n), 2), np.repeat(np.radians([0, 20]), n)
    return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], np.repeat([0, 1], n)


def test_retrieval_scores():
    rng = np.random.default_rng(0)
    s, rel = rng.random((4, 50)), rng.random((4, 50)) < 0.3
    rel[3] = False
    out = retrieval_scores(s, s, rel)
    assert np.allclose(out["ap"][:3], [average_precision_score(r, v) for r, v in zip(rel[:3], s[:3])])
    assert all(np.isnan(v[3]) for v in out.values())
    assert np.allclose(retrieval_scores(rel[:3].astype(float), s[:3], rel[:3])["ap"], 1)  # oracle
    tied = retrieval_scores(np.zeros((1, 3)), np.array([[0.1, 0.9, 0.5]]), np.array([[False, True, False]]))
    assert tied["ap"][0] == 1  # ties follow the second score


def test_self_tuned_adapts_to_density():
    x = np.radians(np.r_[np.linspace(0, 1, 20), np.linspace(40, 80, 20)])  # angles: a dense and a sparse group
    x, q = np.c_[np.cos(x), np.sin(x)], np.c_[np.cos(np.radians([0.5, 60])), np.sin(np.radians([0.5, 60]))]
    s = self_tuned(q, x, 5)
    assert (s > 0).any() and s.max() <= 1
    assert np.isclose(np.sort(s[0])[-5], np.sort(s[1])[-5], atol=0.35)  # the 5th neighbour is about as similar in both groups
    assert s[0].argmax() < 20 <= s[1].argmax()


def test_chaining_follows_the_arc_where_cosine_crosses_over():
    x, arc = arcs(60)  # short enough for 64 steps to reach the far end
    q, rel = x[[0, 60]], arc[[0, 60]][:, None] == arc[None]
    cos = q @ x.T
    c = chained(q, x, [1, 64], n_neighbors=5)
    ap = {k: retrieval_scores(v, cos, rel)["ap"].mean() for k, v in {"cos": cos, **c}.items()}
    assert ap[64] > 0.95 > ap["cos"]


def test_chained_is_the_matrix_power():
    x = arcs(30)[0]
    a = knn_graph(x, 4).toarray()
    p = a / a.sum(1, keepdims=True)
    s = self_tuned(x[:3], x, 4)
    enter = np.where(s >= np.sort(s, 1)[:, [-4]], s, 0)
    want = enter / enter.sum(1, keepdims=True) @ np.linalg.matrix_power(p, 3) / a.sum(1)
    assert np.allclose(chained(x[:3], x, [3], 4)[3], want)
