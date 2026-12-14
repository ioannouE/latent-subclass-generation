import itertools

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

import torch.nn.functional as F

from lsgen.data.datasets import CarsIndexedView, CarsNuisanceViews, CarsTwoViews, replace_background
from lsgen.methods.repr.falcon import Falcon, assign_fine_to_coarse, coarse_log_prob, coarse_neighbors
from lsgen.methods.repr.losses import contrastive_loss, lejepa_loss, sigreg_loss, supcon_loss
from lsgen.methods.repr.maskcon import MaskCon, maskcon_loss
from lsgen.methods.repr.scgm import joint_prob, scgm_loss, sinkhorn_knopp

E1, E2, E3, E4 = torch.eye(4)
TAU = 0.1


def test_simclr_known_values():
    z = torch.stack([E1, E2, E1, E2])  # both views aligned, other images orthogonal
    expected = -(1 / TAU - np.log(np.exp(1 / TAU) + 2))  # positive at 1/tau; the 2 other rows at 0
    assert np.isclose(supcon_loss(z, torch.tensor([0, 1, 0, 1]), TAU), expected, atol=1e-5)
    collapsed = torch.ones(6, 4)  # everything identical: every row is a tie, loss = log(n - 1)
    assert np.isclose(supcon_loss(collapsed, torch.arange(3).repeat(2), TAU), np.log(5), atol=1e-5)


def test_supcon_pulls_same_make_together():
    make = torch.tensor([0, 0, 1])  # images 0 and 1 share a make
    same = torch.stack([E1, E1, E2, E1, E1, E2])
    split = torch.stack([E1, E2, E3, E1, E2, E3])
    assert contrastive_loss(same, make, 1, 0, TAU) < contrastive_loss(split, make, 1, 0, TAU)
    assert contrastive_loss(same, make, 0, 1, TAU) > contrastive_loss(split, make, 0, 1, TAU)  # SimCLR wants them apart


def test_contrastive_weights_and_gradients():
    z = torch.randn(6, 8, requires_grad=True)
    make = torch.tensor([0, 0, 1])
    a, b = contrastive_loss(z, make, 1, 0, TAU), contrastive_loss(z, make, 0, 1, TAU)
    assert torch.isclose(contrastive_loss(z, make, 1, 1, TAU), a + b) and contrastive_loss(z, make, 0, 0, TAU) == 0
    (a + b).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_two_views_dataset_returns_two_views_and_make_only(tmp_path):
    import pandas as pd
    meta = pd.DataFrame({"id": ["train_00001"], "make_id": [5], "fine_id": [3]})
    (tmp_path / "bbox15_16").mkdir()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(tmp_path / "bbox15_16" / "train_00001.png")
    ds = CarsTwoViews(meta, tmp_path, ["train_00001"], T.Compose([T.RandomHorizontalFlip(0.5), T.ColorJitter(0.5), T.ToTensor()]), size=16)
    v1, v2, make = ds[0]
    assert v1.shape == v2.shape == (3, 16, 16) and make == 5
    assert any(not torch.equal(*[ds[0][i] for i in (0, 1)]) for _ in range(5))  # the views are drawn independently


def test_maskcon_targets():
    k = E1[None]
    queue = torch.stack([E1, E2, E3])
    queue_make = torch.tensor([0, 0, 1])
    q = k.clone()
    logits = torch.tensor([1.0, 1.0, 0.0, 0.0]) / TAU  # [own key, queue]
    log_p = torch.log_softmax(logits, 0)
    # same-coarse entries: E1 (sim 1, weight 1) and E2 (sim 0, weight exp(-1 / t0)); the other make is masked out
    soft = torch.tensor([1.0, 1.0, np.exp(-1 / TAU), 0.0], dtype=torch.float32)
    expected = -(log_p * soft / soft.sum()).sum().float()
    assert torch.isclose(maskcon_loss(q, k, queue, queue_make, torch.tensor([0]), TAU, TAU, 1.0), expected, atol=1e-5)
    # w = 0 is plain MoCo / InfoNCE with the own key as the only positive
    assert torch.isclose(maskcon_loss(q, k, queue, queue_make, torch.tensor([0]), TAU, TAU, 0.0), -log_p[0], atol=1e-5)
    # nothing of the same make in the queue: the target is the own key only
    assert torch.isclose(maskcon_loss(q, k, queue, queue_make, torch.tensor([2]), TAU, TAU, 1.0), -log_p[0], atol=1e-5)


def test_assign_fine_to_coarse_is_optimal():
    rng = np.random.default_rng(0)
    cost, reg = rng.random((6, 3)), 0.5

    def objective(parent):
        m = np.eye(3)[list(parent)]
        return -(cost * m).sum() + reg * (m.sum(0) ** 2).sum() / 3

    best = min((p for p in itertools.product(range(3), repeat=6) if len(set(p)) == 3), key=objective)
    m = assign_fine_to_coarse(cost, reg).numpy()
    assert (m.sum(1) == 1).all() and (m.sum(0) >= 1).all()
    assert np.isclose(objective(m.argmax(1)), objective(best))


def test_coarse_log_prob_and_neighbors():
    logits = torch.randn(4, 6)
    m = torch.eye(3)[[0, 0, 1, 1, 2, 2]]  # fine classes 2c and 2c + 1 belong to coarse class c
    assert torch.allclose(coarse_log_prob(logits, m).exp().sum(1), torch.ones(4), atol=1e-5)
    x = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [-1, 0.0]], dtype=np.float32)
    make = np.array([0, 0, 1, 1, 0])
    assert coarse_neighbors(x, make, 1)[:, 0].tolist() == [1, 0, 3, 2, 1]  # same make only, never itself


def test_two_views_neighbors_and_weak_view(tmp_path):
    import pandas as pd
    ids = [f"train_{i:05d}" for i in range(4)]
    (tmp_path / "bbox15_16").mkdir()
    for i in ids:
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(tmp_path / "bbox15_16" / f"{i}.png")
    meta = pd.DataFrame({"id": ids, "make_id": [0, 0, 1, 1]})
    neighbors = torch.tensor([[1, 2, 3]] * 4)
    ds = CarsTwoViews(meta, tmp_path, ids, T.ToTensor(), size=16, transform_2=T.Compose([T.ToTensor(), lambda x: x * 0]),
                      neighbors=neighbors, n_neighbors=2)
    v1, v2, near, make = ds[0]
    assert v1.shape == (3, 16, 16) and v2.abs().sum() == 0 and near.shape == (2, 3, 16, 16) and make == 0


def _tiny_net(out):
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, out))


def test_maskcon_and_falcon_step():
    torch.manual_seed(0)
    x, make = torch.randn(8, 3, 2, 2), torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    mc = MaskCon(_tiny_net(5), 5, queue=16, momentum=0.9, t=0.1, t0=0.1, w=1.0, device="cpu")
    loss = mc.loss((x, x + 0.1, make))
    loss.backward()
    assert torch.isfinite(loss) and mc.queue_make[:8].tolist() == make.tolist() and mc.ptr == 8
    net = _tiny_net(6)
    fc = Falcon(net, num_fine=6, num_coarse=2, device="cpu", lambdas=(0.5, 0.5, 2.0), temperature=0.9, beta_reg=0.1,
                solve_every=1, soft_epochs=2, ema_decay=0.9)
    fc.start_epoch(1)
    loss = fc.loss((x, x + 0.1, torch.randn(8, 3, 3, 2, 2), make))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    fc.end_step(0), fc.end_step(1)  # step 1 re-solves M from the collected predictions
    assert (fc.m.sum(1) == 1).all() and (fc.m.sum(0) >= 1).all()
    teacher = [p.clone() for p in fc.ema.net.parameters()]
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)  # an optimiser step on the student
    fc.loss((x, x + 0.1, torch.randn(8, 3, 3, 2, 2), make))
    assert all(not torch.equal(a, b) for a, b in zip(teacher, fc.ema.net.parameters()))  # the EMA teacher follows the student


def test_replace_background_keeps_the_box_and_replaces_the_rest():
    img, scenery = Image.new("RGB", (8, 8), (200, 0, 0)), Image.new("RGB", (8, 8), (0, 0, 200))
    out = np.array(replace_background(img, (2, 2, 6, 5), scenery))
    assert (out[2:5, 2:6] == (200, 0, 0)).all() and (out.sum(2)[~np.pad(np.ones((3, 4), bool), ((2, 3), (2, 2)))] == 200).all()


def test_nuisance_views_return_views_parameters_and_make_only(tmp_path):
    import pandas as pd
    meta = pd.DataFrame({"id": ["train_00001", "train_00002"], "make_id": [5, 6], "fine_id": [3, 4]})
    (tmp_path / "bbox15_16").mkdir()
    for i in meta.id:
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(tmp_path / "bbox15_16" / f"{i}.png")
    boxes, post = np.array([[2.0, 4.0, 14.0, 12.0]] * 2), T.Compose([T.ToTensor()])
    for invariance in (True, False):
        ds = CarsNuisanceViews(meta, tmp_path, list(meta.id), T.RandomResizedCrop(16, scale=(0.5, 1.0)), post, boxes, size=16,
                               invariance=invariance, swap_p=0.5, mask_p=0.5)
        v1, v2, params, make = ds[1]
        assert v1.shape == v2.shape == (3, 16, 16) and params.shape == (2, 2) and make == 6
        assert set(params[:, 0].tolist()) <= set(range(6)) and set(params[:, 1].tolist()) <= {0, 1}
        assert invariance or (params[:, 0] == 0).all()  # no colour permutation without invariance


def test_sigreg_prefers_isotropic_gaussian():
    torch.manual_seed(0)
    gauss = torch.randn(2048, 16)
    collapsed = gauss[:, :1] * torch.ones(1, 16)  # rank 1
    stretched = gauss * torch.linspace(0.1, 3, 16)  # anisotropic
    null = sigreg_loss(gauss)  # the statistic is scaled by N, so its null value is O(1)
    assert null < 3
    assert sigreg_loss(collapsed) > 50 * null
    assert sigreg_loss(stretched) > 50 * null


def test_lejepa_invariance_term():
    torch.manual_seed(0)
    z = torch.randn(2, 512, 8)
    aligned = torch.stack([z[0], z[0]])
    assert lejepa_loss(aligned, lam=0.0) == 0
    assert lejepa_loss(z, lam=0.0) > 0.5


def test_scgm_matches_original():
    """Line-by-line transcription of the original ResNet.loss (beta 1, ang_norm False, norm_type 'logit') and forward_to_prob."""
    torch.manual_seed(0)
    emb, mu_y, mu_z = torch.randn(8, 16), torch.randn(3, 16), torch.randn(5, 16)
    make, q = torch.randint(0, 3, (8,)), torch.randint(0, 5, (8,))
    y, q1 = F.one_hot(make, 3).float(), F.one_hot(q, 5).float()
    x, my, mz = F.normalize(emb, p=2, dim=1), F.normalize(mu_y, p=2, dim=1), F.normalize(mu_z, p=2, dim=1)
    ls1 = F.cross_entropy(x @ mz.t() / TAU, q1.argmax(1))
    ls2 = (-torch.log(torch.exp((y @ my) @ mz.t()) / torch.exp(my @ mz.t()).sum(0).view(1, -1)) * q1).sum() / 8
    ls3 = F.cross_entropy(F.relu(x) @ mu_y.t(), y.argmax(1))
    assert torch.isclose(scgm_loss(emb, q, make, mu_y, mu_z, TAU, 0.5), 0.5 * (ls1 + ls2) + ls3, atol=1e-5)
    p_z_x = torch.exp(x @ mz.t() / TAU)
    expected = p_z_x / p_z_x.sum(1).view(-1, 1) * torch.exp((y @ my) @ mz.t()) / torch.exp(my @ mz.t()).sum(0).view(1, -1)
    assert torch.allclose(joint_prob(emb, make, mu_y, mu_z, TAU), expected, atol=1e-6)


def test_sinkhorn_equipartitions():
    rng = np.random.default_rng(0)
    prob = rng.dirichlet(np.ones(3), size=60)
    prob[:, 0] += 1  # every row prefers subclass 0
    prob /= prob.sum(1, keepdims=True)
    q, argmax = sinkhorn_knopp(prob, 25)
    assert np.allclose(q.sum(1), 1 / 60) and np.allclose(q.sum(0), 1 / 3, rtol=0.01)
    assert (np.bincount(argmax, minlength=3) == 20).all()


def test_indexed_view_dataset_returns_view_make_and_index(tmp_path):
    import pandas as pd
    meta = pd.DataFrame({"id": ["train_00001", "train_00002"], "make_id": [5, 6], "fine_id": [3, 4]})
    (tmp_path / "bbox15_16").mkdir()
    for i in meta.id:
        Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(tmp_path / "bbox15_16" / f"{i}.png")
    ds = CarsIndexedView(meta, tmp_path, list(meta.id), T.ToTensor(), size=16)
    v, make, idx = ds[1]
    assert v.shape == (3, 16, 16) and make == 6 and idx == 1
