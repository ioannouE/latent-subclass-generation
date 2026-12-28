import numpy as np
from sklearn.preprocessing import normalize
from merge_rule import length, cut, merge_path, centers


def test_dimension_and_determinant():
    for shape in [(8, 128), (152, 128), (7, 1024)]:
        n, d = shape
        x = normalize(np.random.default_rng(42).standard_normal(shape))
        ref = (n+d)/2 * np.linalg.slogdet(np.eye(n) + d/(16*n) * x@x.T)[1] / np.log(2)
        np.testing.assert_allclose(length(x), ref, rtol=1e-10)


def test_first_rejection_and_forced_cut():
    ids = np.repeat(np.arange(4), 100)
    x = np.repeat(np.eye(4, 128), 100, axis=0)
    x[100:200] = x[0]
    steps, k = merge_path(x, ids, 2.)
    assert k == 3 and steps[0][:2] == (0, 1)
    np.testing.assert_array_equal(cut(ids, steps, k), cut(ids, steps, 3))
    assert cut(ids, steps, 1).max() == 0
    assert steps[1][2] <= 0
    np.testing.assert_array_equal(cut(ids, steps, 4), ids)
    assert merge_path(x, ids, .1)[1] == 4


def test_nested_cuts():
    x = normalize(np.random.default_rng(0).normal(size=(40, 128)))
    ids = np.arange(40) % 8
    steps, _ = merge_path(x, ids, 1.1)
    for k in range(2, 9):
        before, after = cut(ids, steps, k), cut(ids, steps, k-1)
        assert all(len(set(after[before == i])) == 1 for i in range(k))
        np.testing.assert_allclose(np.linalg.norm(centers(x, before, k), axis=1), 1., atol=1e-6)
