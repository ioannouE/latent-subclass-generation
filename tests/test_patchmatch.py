import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from lsgen.eval.clustering import knn_graph, neighbour_graph
from lsgen.eval.rerank import OTHER_MAKE, SAME, SAME_MAKE, YEAR, borda, neighbour_errors, precision_at, relation
from lsgen.methods.patchmatch import box_mask, grid_positions, mutual_matches, pair_scores, verify


def grid_tokens(g, d=64, seed=0):
    """(g * g, d) random unit tokens: every patch has its own descriptor."""
    t = torch.randn(g * g, d, generator=torch.Generator().manual_seed(seed))
    return torch.nn.functional.normalize(t, dim=1)


def shifted(t, g, dx, mirror=False):
    """Tokens of the same image moved dx patches to the right (vacated columns get fresh tokens), optionally mirrored first."""
    x = t.view(g, g, -1)
    x = x.flip(1) if mirror else x
    out = grid_tokens(g, t.shape[1], seed=1).view(g, g, -1).clone()
    out[:, dx:] = x[:, :g - dx]
    return out.reshape(g * g, -1)


def test_box_mask_and_positions():
    p = grid_positions(4)
    assert np.isclose(p[0], 0.125 + 0.125j) and np.isclose(p[5], 0.375 + 0.375j)
    assert box_mask((0, 0, 0.5, 0.5), 4).sum() == 4 and box_mask((0, 0, 1, 1), 4).all()


def test_mutual_matches_identity():
    t = grid_tokens(4)
    j, mutual, cos = mutual_matches((t @ t.T)[None], torch.ones(16, dtype=torch.bool), torch.ones(1, 16, dtype=torch.bool))
    assert mutual.all() and (j[0] == torch.arange(16)).all() and torch.allclose(cos, torch.ones(1, 16))


def test_verify_finds_planted_translation_and_mirror():
    rng = np.random.default_rng(0)
    p = torch.as_tensor(rng.random(40) + 1j * rng.random(40), dtype=torch.complex64)
    t = 0.1 + 0.05j
    q = torch.stack([p + t, -p.conj() + t])  # translation; mirrored translation
    q[:, 20:] = torch.as_tensor(rng.random((2, 20)) + 1j * rng.random((2, 20)), dtype=torch.complex64)  # half outliers
    w, valid = torch.ones(2, 40), torch.ones(2, 40, dtype=torch.bool)
    sw, sn = verify(p, q, w, valid, n_hyp=256, tol=0.01, generator=torch.Generator().manual_seed(0))
    assert (sn >= 20).all() and (sn <= 22).all()  # the 20 planted matches (an outlier may fall inside tol by chance)


def test_verified_score_needs_the_layout():
    g = 8
    a = grid_tokens(g)
    perm = torch.randperm(g * g, generator=torch.Generator().manual_seed(2))
    b = torch.stack([shifted(a, g, 1), shifted(a, g, 1, mirror=True), a[perm]])  # moved; mirrored and moved; same parts, scrambled
    ones = torch.ones(g * g, dtype=torch.bool)
    s = pair_scores(a, b, ones, ones.expand(3, -1), torch.as_tensor(grid_positions(g), dtype=torch.complex64),
                    generator=torch.Generator().manual_seed(0), n_hyp=256, tol=0.05)
    assert (s["match"] > 0.85).all()                    # all three share 7/8 or more of the parts
    assert (s["verified"][:2] > 0.8).all() and s["verified"][2] < 0.15  # only the scrambled one fails the layout check


def test_relation_codes():
    fine, model, make = np.array([0, 0, 1, 2, 3]), np.array(["a", "a", "a", "b", "c"]), np.array(["X", "X", "X", "X", "Y"])
    rel = relation(fine, model, make, np.array([0]), np.array([[1, 2, 3, 4]]))
    assert rel.tolist() == [[SAME, YEAR, SAME_MAKE, OTHER_MAKE]]


def test_borda_and_precision():
    base, score = np.array([[3.0, 2, 1, 0]]), np.array([[0.0, 0, 1, 1]])
    rel = np.array([[1, 1, SAME, SAME]])
    assert precision_at(base, rel, 2) == 0 and precision_at(score, rel, 2) == 1
    assert np.argsort(-borda(base, score), 1).tolist() == [[0, 2, 1, 3]]  # rank sums 2, 4, 2, 4; ties broken by base


def test_neighbour_errors_counts():
    rel = np.array([[SAME, OTHER_MAKE, SAME_MAKE, SAME]])
    view = np.array([[True, True, False, False]])
    e = neighbour_errors(rel, view, n_same=np.array([4]), n_same_cross=np.array([2]), n=2)
    assert e["p2"] == 0.5 and e["wrong_other_make"] == 1 and e["wrong_other_make_same_view"] == 1
    assert e["candidate_recall"] == 0.5 and e["cross_view_share_found"] == 0.5 and e["cross_view_share_missed"] == 0.5


def test_neighbour_graph_matches_knn_graph():
    z = np.random.default_rng(0).normal(size=(50, 5))
    d, j = NearestNeighbors(n_neighbors=7).fit(z).kneighbors()
    assert abs(neighbour_graph(d[:, ::-1], j[:, ::-1]) - knn_graph(z, 7)).max() < 1e-12  # order of the lists does not matter
