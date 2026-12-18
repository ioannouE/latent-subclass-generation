import numpy as np

from lsgen.eval.representation import hungarian_acc
from lsgen.methods.sustain import sustain, sustain_fit, sustain_k
from tests.test_representation import blobs


def test_sustain_updates_known_values():
    """Two points at distance 1, activation exp(-1) = 0.37. tau 0.3: no surprise, one cluster that moves by eta; lambda: +eta on recruitment
    (distance 0), then eta * exp(-m) * (1 - m) with m = lambda * 1. tau 0.4: the second point is recruited."""
    x = np.array([[0.0], [1.0]])
    h, lam = sustain(x, 0.3, 10, eta=0.1)
    assert np.isclose(min(h[0, 0], 1 - h[0, 0]), 0.1) and len(h) == 1 and lam == 1
    _, lam = sustain(x, 0.3, 10, attention=True, eta=0.1)
    assert np.isclose(lam, 1.1 + 0.1 * np.exp(-1.1) * (1 - 1.1))
    assert len(sustain(x, 0.4, 10)[0]) == 2 and len(sustain(x, 0.4, 1)[0]) == 1  # k_max caps recruitment


def test_sustain_recovers_blobs_in_any_order():
    x, y = blobs(4)
    for seed in range(3):
        assert sustain_k(x, 20, seed) == 4 and hungarian_acc(y, sustain_fit(x, 20, seed)) == 1
