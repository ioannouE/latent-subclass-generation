"""CPU checks for count estimation, trainer integration and query isolation."""
import numpy as np
from sklearn.preprocessing import normalize
import torch

from common import settings
from estimate import fit
from fit_head import train
from forest import learn, ridge_predictions
from lsgen.methods.repr.ksub.model import oversplit_k
from predict import centered, concatenate, onehot, regression, train_targets, transform, within_permutation


def sample():
    rng = np.random.default_rng(42)
    means = rng.normal(size=(6, 32))
    x = normalize(np.repeat(means, 15, axis=0) + .1*rng.normal(size=(90, 32))).astype("f")
    q = normalize(means).astype("f")
    return (x, q), np.repeat([0, 1], 45)


def test_tasks():
    seen = set()
    for task in range(12):
        cfg, seed, _, recipe, _, _ = settings(task)
        assert recipe["methods"]["a2f"]["k_over"] == 2 and recipe["epochs"] == 100
        seen.add((recipe["labels"], seed))
    assert len(seen) == 12


def test_cuts_and_counts():
    (x, q), y = sample()
    cfg = settings(0)[0]["forest"]
    k, cuts, m, fallback = fit(x, y, 0, cfg, {}, 1)
    original, scale, counts = learn(x, q, y, 0, 1, targets_only=True)
    assert not fallback and abs(scale - m) < 1e-8
    np.testing.assert_array_equal(k, list(counts.values()))
    np.testing.assert_array_equal(onehot(cuts), original[:, 2:])


def test_trainer():
    (x, _), y = sample()
    cfg = settings(0)[3]
    cfg.update(epochs=2, classes_per_batch=2, per_class=12, hidden=64, warmup_epochs=1)
    y = torch.from_numpy(y)
    k = oversplit_k(torch.tensor([3, 3]), 2, torch.bincount(y))
    net, mu, loss, _ = train(cfg, cfg["methods"]["a2f"], 0, torch.from_numpy(x), y, k, torch.device("cpu"))
    assert np.isfinite(loss) and mu.shape == (2, 6, 32)
    assert not net.training and torch.isfinite(net(torch.from_numpy(x))).all()


def test_controls_and_projection():
    (x, q), y = sample()
    cfg = settings(0)[0]
    perm = within_permutation(y, 17)
    assert not np.array_equal(perm, np.arange(len(y)))
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(y)))
    np.testing.assert_array_equal(y, y[perm])
    centered_x = centered(y, x)
    for c in np.unique(y):
        np.testing.assert_allclose(centered_x[y == c].mean(0), 0, atol=1e-6)
    (a, b), coef = regression((x, q), centered_x, 1.)
    expected = ridge_predictions(x, q, centered_x, 1.)
    np.testing.assert_allclose(a, expected[0], atol=1e-6)
    np.testing.assert_allclose(b, q @ coef, atol=1e-6)
    dino = x, q
    base = concatenate(dino, dino)
    counts, cuts, _, _ = fit(x, y, 0, cfg["forest"], {}, 1)
    targets = train_targets(base, cuts, y, dict(enumerate(counts)), 0, 1, cfg["head"])
    for variant in ["joint", "conditional", "shuffled"]:
        train_z, z = transform(dino, base, targets, y, 0, cfg["head"], variant)
        tr, z_one = transform((x, q[:1]), (base[0], base[1][:1]), targets, y, 0, cfg["head"], variant)
        np.testing.assert_allclose(train_z, tr, atol=1e-6)
        np.testing.assert_allclose(z[:1], z_one, atol=1e-6)
        np.testing.assert_allclose(normalize(z[:, :32]), q, atol=1e-6)
