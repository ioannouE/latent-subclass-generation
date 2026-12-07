"""Coarse-contrastive spectrum (lsgen/methods/cspec.py): synthetic classes where every class shares a large nuisance axis (e0) and
class 0 alone has two subclasses split along e1."""
import numpy as np
from sklearn.decomposition import PCA

from lsgen.eval.representation import r4_metric
from lsgen.methods.cspec import cspec_embed


def classes(n=400, d=8, n_classes=5, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.3 * rng.standard_normal((n * n_classes, d))
    x[:, 0] *= 10                                                    # shared nuisance, sd 3 in every class
    coarse = np.repeat(np.arange(n_classes), n)
    fine = np.where(coarse == 0, rng.integers(0, 2, len(x)), 2 + coarse)
    x[coarse == 0, 1] += np.where(fine[coarse == 0] == 1, 1.5, -1.5)  # class-specific subclass axis
    x += 5 * coarse[:, None] * (np.arange(d) == 2)                    # coarse classes apart
    return x, coarse, fine


def top_axis(x, coarse, gamma):
    z, _ = cspec_embed(x, coarse, x, coarse, gamma, m=2)
    a = z[coarse == 0, 0]
    return np.abs([np.corrcoef(a, x[coarse == 0, j])[0, 1] for j in (0, 1)])  # |corr| of the top direction with e0, e1


def test_contrast_drops_shared_axis_and_keeps_subclass_axis():
    x, coarse, _ = classes()
    assert top_axis(x, coarse, np.inf).argmax() == 0  # plain PCA follows the nuisance
    assert top_axis(x, coarse, 0.01)[1] > 0.95         # contrast follows the subclass axis


def test_var_ratio_drops_under_contrast():
    x, coarse, fine = classes()
    rows = np.flatnonzero(coarse == 0)
    vr = {g: r4_metric(cspec_embed(x, coarse, x, coarse, g, m=2)[0], fine)(rows)["var_ratio"] for g in (np.inf, 0.01)}
    assert vr[0.01] < vr[np.inf] - 0.3


def test_gamma_inf_is_pca_and_lambda_is_one_for_background_classes():
    x, coarse, _ = classes()
    z, lams = cspec_embed(x, coarse, x, coarse, np.inf, m=3)
    pca = PCA(3).fit(x[coarse == 1])
    assert np.allclose(np.abs(z[coarse == 1]), np.abs(pca.transform(x[coarse == 1])), atol=1e-6)
    _, lams = cspec_embed(x, coarse, x, coarse, 1e-6, m=1)
    # a plain class looks like the background (top lambda near the finite-sample edge (1 + sqrt(D/n))^2 = 1.3); class 0 does not
    assert lams[1][0] < 1.5 and lams[0][0] > 5
