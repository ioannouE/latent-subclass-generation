"""Part-correspondence score between two images from frozen ViT patch tokens (docs/EXPERIMENT_PATCHMATCH.md): mutual nearest-neighbour
patch matches inside the car's box, then the matches consistent with one 2D similarity transform (RANSAC; the mirrored transform is
tried too, so a car facing left matches one facing right). Positions are complex numbers x + iy in [0, 1]^2 crop coordinates.
Everything is batched over the B candidates of one anchor image, in torch, so it runs on the GPU."""
import math

import numpy as np
import torch


def grid_positions(g):
    """(g * g,) complex centres of the patches of a g x g grid, row-major as ViT tokens, in [0, 1] crop coordinates."""
    r, c = np.divmod(np.arange(g * g), g)
    return (c + 0.5) / g + 1j * (r + 0.5) / g


def box_mask(box, g):
    """(g * g,) bool: patches whose centre lies inside box = (x0, y0, x1, y1) in [0, 1] crop coordinates."""
    p = grid_positions(g)
    return (p.real >= box[0]) & (p.real <= box[2]) & (p.imag >= box[1]) & (p.imag <= box[3])


def mutual_matches(s, mask_a, mask_b):
    """s (B, P, P) cosines between the patches of image a (rows) and of each candidate b (columns); mask_a (P,), mask_b (B, P) bool.
    Returns j (B, P) a's best patch in b, mutual (B, P) bool (also inside both masks), cos (B, P) of that match."""
    s = s.masked_fill(~mask_a[None, :, None], -2).masked_fill(~mask_b[:, None, :], -2)
    j, i = s.argmax(2), s.argmax(1)
    mutual = (i.gather(1, j) == torch.arange(s.shape[1], device=s.device)) & mask_a[None] & mask_b.gather(1, j)
    return j, mutual, s.gather(2, j[..., None])[..., 0]


def verify(p, q, w, valid, n_hyp=128, tol=0.05, max_scale=1.5, max_angle=20.0, generator=None):
    """RANSAC over q ~ a p + c (a complex: scale and rotation) and its mirror q ~ a (-conj p) + c, one per candidate.
    p (P,) and q (B, P) complex positions of the matches, w (B, P) their weights (cosine), valid (B, P) bool.
    Hypotheses come from 2 random matches; a is limited to scale in [1 / max_scale, max_scale] and rotation <= max_angle degrees
    (the crops are normalised to the car's box). Returns (B,) the largest summed weight of the inliers (|a p + c - q| < tol) and
    (B,) their count."""
    B, P = q.shape
    n = valid.sum(1)
    order = torch.sort(valid.float(), dim=1, descending=True, stable=True).indices  # valid matches first
    r = torch.rand(B, n_hyp, 2, generator=generator, device=q.device)
    k = torch.minimum((r * n[:, None, None]).long(), (n[:, None, None] - 1).clamp(min=0))
    idx = order.gather(1, k.view(B, -1)).view(B, n_hyp, 2)
    rows = torch.arange(B, device=q.device)[:, None]
    best_w, best_n = torch.zeros(B, device=q.device), torch.zeros(B, dtype=torch.long, device=q.device)
    for pp in (p, -p.conj()):
        p1, p2, q1, q2 = pp[idx[..., 0]], pp[idx[..., 1]], q[rows, idx[..., 0]], q[rows, idx[..., 1]]
        dp = p2 - p1
        ok = (dp.abs() > 1e-6) & (n[:, None] >= 2)
        a = (q2 - q1) / torch.where(ok, dp, torch.ones_like(dp))
        c = q1 - a * p1
        ok &= (a.abs().log().abs() <= math.log(max_scale)) & (a.angle().abs() <= math.radians(max_angle))
        inl = ((a[..., None] * pp + c[..., None] - q[:, None, :]).abs() < tol) & valid[:, None, :] & ok[..., None]
        sw, sn = (inl * w[:, None, :]).sum(2), inl.sum(2)
        h = sw.argmax(1)
        better = sw[rows[:, 0], h] > best_w
        best_w = torch.where(better, sw[rows[:, 0], h], best_w)
        best_n = torch.where(better, sn[rows[:, 0], h], best_n)
    return best_w, best_n


def pair_scores(ta, tb, mask_a, mask_b, pos, generator=None, **ransac):
    """Scores of image a against its B candidates. ta (P, D), tb (B, P, D) L2-normalised patch tokens; mask_a (P,), mask_b (B, P) the
    car patches; pos (P,) complex grid positions. Each score is a summed cosine divided by sqrt(n_a n_b), the car patch counts:
    `match` over all mutual matches (features only), `verified` over the RANSAC inliers (features and their layout)."""
    s = (tb @ ta.T).transpose(1, 2).float()  # (B, P_a, P_b)
    j, mutual, cos = mutual_matches(s, mask_a, mask_b)
    w = cos.clamp(min=0) * mutual
    vw, vn = verify(pos, pos[j], w, mutual, generator=generator, **ransac)
    norm = (mask_a.sum() * mask_b.sum(1)).float().sqrt()
    return {"match": w.sum(1) / norm, "verified": vw / norm, "n_mutual": mutual.sum(1).float(), "n_inliers": vn.float()}
