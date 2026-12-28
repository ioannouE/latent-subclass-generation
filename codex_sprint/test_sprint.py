"""Small deterministic checks for the validation sprint."""
import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import normalize

from forest import cut, learn, persistence, ridge_predictions
from mass import mass_mode
from partition import improve, objective, statistics


def test_pruning():
    z = np.array([0., .1, .2, 4., 4.1, 4.2, 10., 10.1, 10.2])[:, None]
    tree = linkage(z, method="ward")
    p = cut(tree, mass=3)
    assert np.unique(p).size == 3
    assert np.all(p.reshape(3, 3) == p.reshape(3, 3)[:, :1])
    assert abs(mass_mode([persistence(tree)]) - 3) < .1


def test_conditional_loo():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((16, 5))
    y = rng.standard_normal((16, 3))
    pred, _ = ridge_predictions(x, x[:2], y, 1.)
    for i in range(len(x)):
        j = np.arange(len(x)) != i
        gram = x[j].T @ x[j] + np.eye(5) * np.trace(x.T @ x)/5
        exact = x[i] @ np.linalg.solve(gram, x[j].T @ y[j])
        np.testing.assert_allclose(pred[i], exact, atol=1e-6)


def test_merge_split():
    x = np.repeat(np.eye(3), 8, axis=0)
    init = np.repeat([0, 1, 2], [4, 4, 16])
    before = objective(*statistics(x, init, 3), .12)
    z, after = improve(x, init, 3, .12, 0, 3)
    assert after > before and len(np.unique((x @ z.T).argmax(1))) == 3


def test_inductive_and_noncollapse():
    rng = np.random.default_rng(1)
    means = rng.normal(size=(8, 24))
    x = normalize(np.repeat(means, 15, axis=0) + .1*rng.normal(size=(120, 24))).astype("f")
    train = np.repeat([3, 7], 60)
    q = normalize(means).astype("f")
    a, b, counts = learn(x, q, train, 0, 1, trees=2)
    a2, b2, other = learn(x, q[:1], train, 0, 1, trees=2)
    assert counts == other == {3: 4, 7: 4}
    np.testing.assert_allclose(a, a2, atol=1e-6)
    np.testing.assert_allclose(b[0], b2[0], atol=1e-6)
    np.testing.assert_allclose(normalize(a[:, :x.shape[1]]), x, atol=1e-6)


def test_unsupported_pairs():
    from adaptive import estimates
    d = np.array([[1., 0., 0.], [1., 0., 0.]])
    result = estimates(d, np.array([10, 20]), np.array([2., 4., 8.]))
    assert np.isnan(result["abstain"]).all()


def test_leave_one_out_matching():
    from metrics.eval.summarize import leave_one_out
    assert leave_one_out([0, 0, 1, 1], [1, 1, 0, 0]) == 1
    assert leave_one_out([0, 1], [1, 0]) == 0


def test_joint_is_inductive():
    from joint import joint
    rng = np.random.default_rng(42)
    means = rng.normal(size=(6, 32))
    x = normalize(np.repeat(means, 15, axis=0) + .1*rng.normal(size=(90, 32))).astype("f")
    q = normalize(means).astype("f")
    y = np.repeat([10, 11], 45)
    kwargs = dict(train=y, seed=3, workers=1, forest=dict(trees=2),
                  coarse=.5, fine=.6, strength=.12, penalty=1.)
    (a, b), k = joint((x, q), (x, q), **kwargs)
    (a2, b2), k2 = joint((x, q[:1]), (x, q[:1]), **kwargs)
    assert k == k2 == {10: 3, 11: 3}
    np.testing.assert_allclose(a, a2, atol=1e-6)
    np.testing.assert_allclose(b[:1], b2, atol=1e-6)
    np.testing.assert_allclose(normalize(a[:, :32]), x, atol=1e-6)
