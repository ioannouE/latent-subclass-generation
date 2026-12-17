import numpy as np

from lsgen.eval.clustering import (anneal_mixture, diffusion_fit, equal_spread, fit_mixture, fitter, knn_graph, leiden_fit, merged_groups,
                                   mixture_e_step, mixture_m_step)
from lsgen.eval.representation import cluster_space, hungarian_acc, l2norm, r2_metric, r5_make
from tests.test_representation import blobs


def test_knn_graph_symmetric_and_bounded_with_duplicates():
    x, _ = blobs(2, n=30)
    a = knn_graph(np.concatenate([x, x[:5]]), 10)  # duplicated rows: distance 0, weight 1
    assert (abs(a - a.T) > 1e-12).nnz == 0 and a.diagonal().max() == 0 and a.data.min() > 0 and a.data.max() <= 1


def test_leiden_oracle_k_and_label_free_purity():
    x, y = blobs(3)
    z = cluster_space(x, np.zeros(len(x), int))
    assert hungarian_acc(y, leiden_fit(z, 3)) == 1  # disconnected blobs: bisection reaches exactly 3 communities
    c = leiden_fit(z)
    assert c.max() + 1 >= 3 and all(len(np.unique(y[c == i])) == 1 for i in np.unique(c))  # never merges blobs
    assert (leiden_fit(z, seed=1) == leiden_fit(z, seed=1)).all()


def test_diffusion_eigengap_recovers_blobs():
    x, y = blobs(3)
    z = cluster_space(x, np.zeros(len(x), int))
    assert hungarian_acc(y, diffusion_fit(z)) == 1 and hungarian_acc(y, diffusion_fit(z, 3)) == 1


def test_r2_and_r5_with_graph_fits():
    x, y = blobs(3)
    make = np.zeros(len(x), int)
    z = cluster_space(x, make)
    m = r2_metric(z, make, y, {0: 99}, label_free=True, fit=fitter("diffusion"))(np.arange(len(x)))  # the oracle K is not used
    assert m["acc"] == 1 and m["khat"] == 3
    r = r5_make(z, 3, n_boot=3, fit=fitter("leiden"))
    assert np.allclose(r["ari_seeds"], 1) and np.allclose(r["ari_boot"], 1)


def test_full_embedding_space_and_graph_fit_on_it():
    x, y = blobs(3)
    z = cluster_space(x, np.zeros(len(x), int), None)  # no PCA
    assert z.shape == x.shape and np.allclose(z, l2norm(x))
    assert hungarian_acc(y, diffusion_fit(z, 3)) == 1 and hungarian_acc(y, leiden_fit(z, 3)) == 1


def test_knn_graph_class_smaller_than_n_neighbors():
    from lsgen.eval.clustering import knn_graph
    z = np.random.default_rng(0).normal(size=(10, 3))
    a = knn_graph(z, n_neighbors=15).toarray()  # 9 neighbours each: complete graph without self-loops
    assert a.shape == (10, 10) and (a > 0).sum() == 90 and np.allclose(a, a.T)


def sphere_groups(sizes, d=10, sep=10.0, seed=0):
    """Groups of the given sizes around orthogonal directions, on the unit sphere."""
    y = np.repeat(np.arange(len(sizes)), sizes)
    return l2norm(sep * np.eye(d)[y] + np.random.default_rng(seed).normal(size=(len(y), d))), y


def test_mixture_em_never_lowers_the_likelihood():
    x, _ = sphere_groups([80, 30, 10], sep=2.0)
    for background in (0, 1):
        r = np.random.default_rng(1).dirichlet(np.ones(3 + background), len(x))
        ll = []
        for _ in range(50):
            r, value = mixture_e_step(x, mixture_m_step(x, r, 3))
            ll.append(value)
        assert np.allclose(r.sum(1), 1) and np.diff(ll).min() > -1e-9 and ll[-1] > ll[0]


def test_mixture_recovers_groups_of_unequal_size():
    x, y = sphere_groups([80, 30, 10])
    p = fit_mixture(x, 0.6 * np.eye(3)[y] + 0.4 / 3, 3)
    assert hungarian_acc(y, mixture_e_step(x, p)[0].argmax(1)) == 1
    assert np.allclose(np.sort(p["pi"]), [10 / 120, 30 / 120, 80 / 120], atol=0.01)


def test_annealed_mixture_separates_two_groups():  # with more groups it may leave centres merged (docs/EXPERIMENT_SOFT.md, M2)
    x, y = sphere_groups([60, 40])
    assert hungarian_acc(y, mixture_e_step(x, anneal_mixture(x, 2, kappa=50.0))[0].argmax(1)) == 1


def test_mixture_background_takes_the_outliers():
    x, y = sphere_groups([60, 60], sep=20.0)
    out = l2norm(np.random.default_rng(2).normal(size=(12, 10)) - 2 * np.eye(10)[:2].sum(0))  # away from both groups
    r = np.column_stack([0.95 * np.eye(2)[np.r_[y, np.zeros(12, int)]], np.full(132, 0.05)])
    r = mixture_e_step(np.concatenate([x, out]), fit_mixture(np.concatenate([x, out]), r, 2))[0]
    assert r[:120, 2].max() < 0.5 < r[120:, 2].min()


def test_equal_spread_gives_each_encoder_the_same_variance():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 5)), 10 * rng.normal(size=(200, 3))
    train, other = equal_spread([a, b], [a[:7], b[:7]])
    assert np.allclose([train[:, :5].var(0).sum(), train[:, 5:].var(0).sum()], 1) and np.allclose(other, train[:7])


def test_merged_groups_marks_subclasses_that_share_a_home_cluster():
    fine = np.repeat([0, 1, 2, 3], 10)
    cluster = np.r_[np.zeros(10), np.zeros(8), np.ones(2), np.full(10, 2), np.ones(6), np.full(4, 2)].astype(int)
    assert merged_groups(fine, cluster).tolist() == [0, 0, -1, -1]  # 0 and 1 share cluster 0; 3 has cluster 1 to itself
