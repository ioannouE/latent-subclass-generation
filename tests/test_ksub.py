import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score

from lsgen.data.labels import coarse_classes
from lsgen.methods.repr.ksub.losses import ksub_loss, pair_weights, sub_loss, var_loss
from lsgen.methods.repr.ksub.model import (assignment_ari, assignment_entropy, ema_update, estimate_k, head, init_prototypes, mass_update,
                                           merge_clusters, oversplit_k, prototype_totals, soft_assign, soft_prototypes)
from lsgen.methods.repr.losses import supcon_loss
from lsgen.utils import REPO_ROOT

K_C = torch.tensor([2, 3, 1])  # padded to K = 3


def batch(n=24, d=16, seed=0):
    """Features f (n, d), coarse labels (3 classes) and soft assignments r to the k-means prototypes of each image's class."""
    g = torch.Generator().manual_seed(seed)
    f, coarse = F.normalize(torch.randn(n, d, generator=g), dim=1), torch.arange(n) % 3
    return f, coarse, soft_assign(f, coarse, init_prototypes(f, coarse, K_C.tolist(), seed=0), K_C)


def test_untrained_head_gives_z_equal_f():
    f, _, _ = batch()
    net = head(f.shape[1], 32)
    assert torch.equal(net.g(f), torch.zeros_like(f))  # zero-initialised last layer: the residual is exactly 0
    assert torch.equal(net(f), F.normalize(f, dim=1))
    assert torch.allclose(net(f), f, atol=1e-6)  # f is already unit-norm; re-normalising may change the last bit


def test_soft_assignments_live_on_own_class_prototypes():
    _, coarse, r = batch()
    assert torch.allclose(r.sum(1), torch.ones(len(r)))
    assert (r[:, 1:][coarse == 2] == 0).all() and (r[:, 2][coarse == 0] == 0).all()  # padding gets no weight


def test_pair_weights_zero_across_coarse_classes():
    _, coarse, r = batch()
    w = pair_weights(r, coarse)
    assert (w[coarse[:, None] != coarse[None, :]] == 0).all()
    assert (w.diagonal() == 0).all()
    assert (w[(coarse[:, None] == coarse[None, :]) & ~torch.eye(len(r), dtype=torch.bool)] > 0).all()


def test_sub_loss_has_no_cross_class_terms():
    f, coarse, r = batch()
    per_class = [(coarse == c).sum() * sub_loss(f[coarse == c], coarse[coarse == c], r[coarse == c]) for c in range(3)]
    assert torch.allclose(sub_loss(f, coarse, r), sum(per_class) / len(f))  # = the classes computed separately


def test_coarse_only_is_plain_supcon():
    f, coarse, r = batch()
    z = F.normalize(f + 0.1 * torch.randn_like(f), dim=1)
    loss, terms = ksub_loss(z, f, coarse, r, {"coarse": 1.0, "sub": 0.0, "var": 0.0})
    assert list(terms) == ["coarse"]
    assert torch.equal(loss, supcon_loss(z, coarse, 0.1))


def test_var_loss_zero_when_z_is_f():
    f, coarse, r = batch()
    assert var_loss(f, f, coarse, r) == 0
    shrunk = F.normalize(f + 5 * torch.stack([f[coarse == c].mean(0) for c in coarse]), dim=1)  # pulled to class means
    assert var_loss(shrunk, f, coarse, r) > 0.1


def test_var_floor_scales_the_hinge():
    f, coarse, r = batch()
    half = F.normalize(f[0], dim=0) + 0.5 * (f - f[0])  # spread 0.25 of f's in every group (exact before normalisation)
    assert torch.isclose(var_loss(half, f, coarse, r, floor=1.0), torch.tensor(0.75), atol=1e-5)
    assert var_loss(half, f, coarse, r, floor=0.25 - 1e-4) == 0  # at or above the floor: no loss
    assert ksub_loss(half, f, coarse, r, {"var": 1.0, "var_floor": 0.5})[1]["var"] > 0


def test_init_prototypes_with_fit_are_cluster_means():
    f, coarse, _ = batch()
    halves = lambda z, k, seed: np.arange(len(z)) * k // len(z)  # noqa: E731  stand-in clustering: k contiguous blocks
    mu = init_prototypes(f, coarse, [2, 2, 1], seed=0, fit=halves)
    x = f[coarse == 0]
    assert torch.allclose(mu[0, 1], F.normalize(x[len(x) // 2:].mean(0), dim=0), atol=1e-6)
    assert torch.equal(mu[2, 1], torch.zeros(f.shape[1]))  # padding for the K_c = 1 class


def test_ema_update_moves_only_prototypes_in_the_batch():
    f, coarse, r = batch()
    mu = init_prototypes(f, coarse, K_C.tolist(), seed=0)
    before = mu.clone()
    keep = coarse != 2
    ema_update(mu, f[keep], coarse[keep], r[keep], momentum=0.5)
    assert torch.equal(mu[2], before[2])
    assert not torch.equal(mu[0, :2], before[0, :2])
    assert torch.allclose(mu[:2].norm(dim=2)[K_C[:2, None] > torch.arange(3)], torch.ones(5))


def test_prototype_totals_are_scaled_cluster_sums():
    f, coarse, _ = batch()
    mu = init_prototypes(f, coarse, K_C.tolist(), seed=0)
    total = prototype_totals(f, coarse, mu, K_C, per_class=4)  # 8 images per class
    assert torch.allclose(total.sum(1)[0], f[coarse == 0].sum(0) * 4 / 8, atol=1e-6)
    assert torch.equal(total[2, 1:], torch.zeros(2, f.shape[1]))  # padding


def test_soft_prototypes_are_weighted_means_and_soften_shares_images():
    gen = torch.Generator().manual_seed(0)
    y = torch.arange(3).repeat_interleave(30)
    z = F.normalize(4 * torch.eye(12)[y] + torch.randn(90, 12, generator=gen), dim=1)
    coarse = torch.cat([torch.zeros(60, dtype=torch.long), torch.ones(30, dtype=torch.long)])  # 2 groups in class 0, 1 in class 1
    mu, r = soft_prototypes(z, coarse, [2, 1], seed=0)
    assert torch.allclose(r.sum(1), torch.ones(90)) and not r[60:, 1].any() and not mu[1, 1].any()  # padding
    assert torch.allclose(mu[0, 0], F.normalize(r[:60, 0] @ z[:60], dim=0), atol=1e-5)
    assert adjusted_rand_score(y[:60], r[:60].argmax(1)) == 1
    softer = soft_prototypes(z, coarse, [2, 1], seed=0, soften=4)[1]
    assert softer[:60].max(1).values.mean() < r[:60].max(1).values.mean()
    total = prototype_totals(z, coarse, mu, torch.tensor([2, 1]), per_class=6, r=r)
    assert torch.allclose(F.normalize(total, dim=2), mu, atol=1e-5)


def test_mass_update_step_grows_with_the_weight_of_the_images():
    x, y = torch.eye(2)
    start = torch.stack([x, x, x])[None]  # one class, 3 prototypes at x; the batch holds 10 images at y
    z, coarse = y.expand(10, 2), torch.zeros(10, dtype=torch.long)
    r = torch.tensor([[0.0, 0.1, 0.9]]).expand(10, 3)
    mu, total = start.clone(), start.clone()
    mass_update(mu, total, z, coarse, r, momentum=0.9)
    assert torch.allclose(mu[0, 0], x)  # no images: stays put
    assert 0 < mu[0, 1] @ y < mu[0, 2] @ y
    assert torch.allclose(mu[0, 2], F.normalize(0.9 * x + 0.1 * 9 * y, dim=0))
    two_mu, two_total = torch.cat([mu, mu]), torch.cat([total, total])
    mass_update(two_mu, two_total, z, coarse + 1, r)
    assert torch.equal(two_mu[0], mu[0]) and torch.equal(two_total[0], total[0])  # class 0 is not in the batch: unchanged


def test_k_c_per_scheme():
    body = coarse_classes(REPO_ROOT / "data", "maskcon_new")
    assert body.index.tolist() == list(range(8)) and body.K_c.sum() == 196 and body.K_c.max() == 50  # Sedan
    make = coarse_classes(REPO_ROOT / "data", "make")
    assert len(make) == 49 and make.K_c.sum() == 189
    assert (coarse_classes(REPO_ROOT / "data" / "cifar100", "cifar100").K_c == 5).all()


def test_assignment_ari_is_one_before_training():
    f, coarse, _ = batch()
    mu = init_prototypes(f, coarse, K_C.tolist(), seed=0)  # z = f and mu = mu0: all three assignments coincide
    for ari in assignment_ari(f, f, coarse, mu, mu.clone(), K_C, seed=0):  # per class; NaN for the K_c = 1 class
        assert ari[:2].tolist() == [1.0, 1.0] and np.isnan(ari[2])


def test_assignment_entropy_is_one_when_uniform_and_near_zero_when_sharp():
    f, coarse, _ = batch()
    same = F.normalize(torch.ones(3, 3, f.shape[1]), dim=2)  # all prototypes equal: r uniform over the K_c of each class
    assert np.allclose(assignment_entropy(f, coarse, same, K_C, tau_a=0.05)[:2], 1.0)
    sharp = assignment_entropy(f, coarse, init_prototypes(f, coarse, K_C.tolist(), seed=0), K_C, tau_a=1e-4)
    assert (sharp[:2] < 0.01).all() and np.isnan(sharp[2])  # NaN for the K_c = 1 class


def test_estimate_k_recovers_blobs_per_class():
    """Label-free K-hat from coarse labels only: class 0 holds 2 well-separated blobs, class 1 holds 4."""
    g, rows, coarse = torch.Generator().manual_seed(0), [], []
    for c, k in enumerate((2, 4)):
        for b in range(k):
            rows.append(10.0 * torch.eye(20)[5 * c + b] + torch.randn(60, 20, generator=g))
            coarse += [c] * 60
    f, coarse = F.normalize(torch.cat(rows), dim=1), torch.tensor(coarse)
    for criterion, pcs in (("silhouette", 50), ("silhouette", None), ("stability", 50), ("eigengap", 50)):
        assert estimate_k(f, coarse, 2, k_max=8, seed=0, criterion=criterion, pcs=pcs).tolist() == [2, 4], criterion


def test_oversplit_k_rounds_up_and_caps_at_class_size():
    k_hat, n_c = torch.tensor([2, 5, 7, 40]), torch.tensor([100, 100, 100, 60])
    assert oversplit_k(k_hat, 1.0, n_c).tolist() == [2, 5, 7, 40]  # alpha 1: the plug-in K-hat
    assert oversplit_k(k_hat, 1.5, n_c).tolist() == [3, 8, 11, 60]  # ceil, and never more prototypes than images


def test_merge_clusters_undoes_a_random_split_but_keeps_separate_blobs():
    """Three well-separated blobs, each cut into two random halves (no two-cluster structure inside a blob): the six clusters merge back
    into exactly the three blobs. Labelled by blob from the start, nothing merges."""
    rng = np.random.default_rng(0)
    blob = np.repeat(np.arange(3), 80)
    x = 10.0 * np.eye(50)[blob] + rng.normal(size=(240, 50))
    merged = merge_clusters(x, 2 * blob + rng.integers(2, size=240))
    assert merged.max() == 2 and all(len(set(merged[blob == b])) == 1 for b in range(3))
    assert merge_clusters(x, blob).tolist() == blob.tolist()
