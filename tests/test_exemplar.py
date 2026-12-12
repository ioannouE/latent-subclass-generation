"""Exemplar similarities (lsgen/methods/exemplar.py) and same-subclass retrieval (lsgen/eval/retrieval.py)."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from lsgen.eval.clustering import knn_graph
from lsgen.eval.retrieval import retrieval_scores
from lsgen.methods.exemplar import chain_k, chained, plateau_steps, self_tuned, train_similarity, walk_support
from lsgen.methods.repr.ksub.losses import batch_weights, exemplar_loss, pair_loss, variance_floor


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


def test_train_similarity_links_the_arc_where_cosine_crosses_over():
    x, arc = arcs(60)
    same = (arc[:, None] == arc[None]) & ~np.eye(len(x), dtype=bool)
    for kind in ("chained", "cosine"):
        s = train_similarity(x, kind, n_neighbors=5)
        assert np.allclose(s.max(1), 1) and (np.diag(s) == 0).all()
    s = train_similarity(x, "chained", n_neighbors=5)
    assert s[~same].max() == 0  # the graph of the arcs is not connected: no weight across
    assert s[30, 31] > s[30, 45] > 0  # fades along the arc


def test_exemplar_loss_prefers_the_target_neighbours():
    coarse = torch.tensor([0, 0, 0, 0, 1, 1])
    g = torch.tensor([0, 0, 1, 1, 2, 2])
    w = ((g[:, None] == g[None]) & ~torch.eye(6, dtype=torch.bool)).float()
    z = torch.nn.functional.one_hot(g, 4).float()
    swapped = z[[0, 2, 1, 3, 4, 5]]
    assert pair_loss(z, coarse, w) < pair_loss(swapped, coarse, w)
    f = torch.nn.functional.normalize(torch.randn(6, 4, generator=torch.Generator().manual_seed(0)), dim=1)
    x = f.clone().requires_grad_()
    loss, _ = exemplar_loss(x, f, coarse, w, {"coarse": 0.1, "sub": 1.0, "var": 1.0})
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert variance_floor(f, f, torch.ones(6, 1)) == 0 and variance_floor(0.1 * f, f, torch.ones(6, 1)) > 0.9


def test_batch_weights_match_the_class_matrices():
    coarse = torch.tensor([0, 1, 0, 1, 0])
    sims = [torch.arange(9.0).view(3, 3), 10 + torch.arange(4.0).view(2, 2)]
    position = torch.tensor([0, 0, 1, 1, 2])
    w = batch_weights(sims, position, coarse, torch.tensor([4, 1, 0]))
    assert torch.equal(w, torch.tensor([[8.0, 0, 6], [0, 10, 0], [2, 0, 0]]))


def test_plateau_steps_stops_when_the_walk_has_filled_its_group():
    """Four far-apart groups of 150 images: the walk's reach levels off at one group, and the chosen length is where it has (nearly) filled it."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(150, 2)) + 20 * np.array(c) for c in [(0, 0), (0, 1), (1, 0), (1, 1)]])
    support = walk_support(x, [1, 2, 4, 8, 16, 32, 64, 128, 256])
    assert support[1] < 30 and 140 < support[256] <= 150
    t = plateau_steps(support, len(x))
    assert support[t] > 100 and support[2 * t] / support[t] < 1.1
    assert plateau_steps({1: 10.0, 2: 400.0, 4: 600.0}, 600) == 1  # beyond half the class it is not a group


def test_chain_k_merges_the_pieces_of_each_group():
    """Four far-apart groups of 150 images, over-split into 30 pieces: walks mix the pieces of a group and never cross groups -> K-hat 4;
    one group alone -> 1."""
    rng = np.random.default_rng(0)
    groups = [rng.normal(size=(150, 2)) + 20 * np.array(c) for c in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    assert chain_k(np.concatenate(groups), k_max=30, t=64) == 4
    assert chain_k(groups[0], k_max=30, t=64) == 1
