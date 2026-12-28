"""Correctness-critical pieces of the sprint on synthetic data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import class_scores, l2, paired_bootstrap  # noqa: E402
from consensus import coassociation  # noqa: E402
from gate import class_stats, group_map  # noqa: E402


def blobs(rng, scale_signal, scale_noise, k=4, n=60, d=20):
    """k groups that differ along dimension 0-1 only, with a strong shared nuisance along dimension 2."""
    y = np.repeat(np.arange(k), n)
    x = rng.normal(0, .1, (k * n, d))
    x[:, :2] += scale_signal * rng.permutation(np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]))[y]
    x[:, 2] += rng.normal(0, scale_noise, k * n)
    return x, y


def test_map_from_other_classes_suppresses_shared_nuisance():
    rng = np.random.default_rng(0)
    others = [class_stats(*blobs(rng, .5, 3)) for _ in range(5)]
    x, y = blobs(rng, .5, 3)
    z = (x - x.mean(0)) @ group_map(others, .01)
    ratio = lambda a: class_stats(a, y)[1].trace() / class_stats(a, y)[0].trace()  # noqa: E731
    assert ratio(z) > 20 * ratio(x)


def test_class_stats_matches_direct_scatter_and_drops_singletons():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(30, 4)), np.repeat([0, 1, 2], 10)
    w, b, dof, n = class_stats(np.vstack([x, 9 * np.ones((1, 4))]), np.append(y, 7))
    direct = sum((x[y == g] - x[y == g].mean(0)).T @ (x[y == g] - x[y == g].mean(0)) for g in range(3))
    c = x - x.mean(0)
    assert np.allclose(w, direct) and np.allclose(w + b, c.T @ c) and (dof, n) == (27, 30)


def test_coassociation_separates_blobs():
    x, y = blobs(np.random.default_rng(2), 2, .1)
    a = coassociation(x[None], 4, 0, runs=30)
    same = y[:, None] == y[None]
    assert a[~same].max() < .05 and a[same].mean() > .4


def test_scores_and_paired_bootstrap():
    x, y = blobs(np.random.default_rng(3), 2, .1)
    s = class_scores(l2(x), l2(x[::3]), y, y[::3], 4, 4, 0)
    assert s["map"].mean() > .99 and s.acc.mean() > .99
    d, lo, hi = paired_bootstrap(np.ones(40), np.r_[np.zeros(20), np.ones(20)], np.repeat([0, 1], 20))
    assert (d, lo, hi) == (.5, .5, .5)
