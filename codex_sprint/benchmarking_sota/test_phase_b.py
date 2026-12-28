import numpy as np
from sklearn.preprocessing import normalize
import torch

from bucsfr import length, merge, contrast
from discovery import discover


def test_coding_and_disjoint_merges():
    x = normalize(np.random.default_rng(42).normal(size=(9, 128)))
    np.testing.assert_allclose(length(x @ x.T, 9, 128), length(x.T @ x, 9, 128))
    z = np.repeat(x[:1], 12, axis=0)
    ids = np.repeat(np.arange(4), 3)
    assert len(np.unique(merge(z, ids, 2))) == 2
    assert len(np.unique(merge(z, ids, 0))) == 4


def test_no_same_parent_in_queue():
    q = torch.eye(4, requires_grad=True)
    loss = contrast(q, q.detach(), torch.eye(4), torch.zeros(4, 4, dtype=torch.bool),
                    (torch.eye(4), torch.arange(4)), .2)
    loss.backward()
    assert torch.isfinite(q.grad).all()


def test_all_noise():
    pred, count, noise = discover("hdbscan", np.eye(12), np.eye(12)[:2], 0,
                                  dict(min_cluster_size=8, min_samples=3))
    assert noise == 12 and count == 1 and not pred.any()
