"""Apply saved iteration 2 maps to new features without a train gallery or query labels."""
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize
import torch

from lsgen.methods.repr.ksub.model import head
from predict import fuse


def project(dino, ksub, map_file):
    """Inputs come from the same frozen encoders and images in matching order."""
    dino, ksub = normalize(dino), normalize(ksub)
    base = normalize(np.column_stack([dino, ksub]))
    with np.load(map_file) as state:
        tree = (dino @ state["tree_map"]).astype("f")
        pred = (base @ state["group_map"]).astype("f")
        return fuse(base, tree, pred, int(state["nc"]), str(state["variant"]), state)


def embed(dino, folder, method="ward_joint"):
    """DINOv3-L features -> representation using a completed Ward run."""
    if method not in ("ward_joint", "conditional", "shuffled"):
        raise ValueError(method)
    folder = Path(folder)
    state = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    net = head(dino.shape[1], state["head"]["g.0.weight"].shape[0])
    net.load_state_dict(state["head"])
    net.eval()
    x = normalize(np.asarray(dino, dtype="f"))
    with torch.no_grad():
        ksub = torch.cat([net(b) for b in torch.from_numpy(x).split(2048)]).numpy()
    return project(x, ksub, folder / "test" / f"{method}_maps.npz")


def assign_saved(z, coarse, centers_file):
    """Only this within-parent assignment requires a coarse label."""
    pred = np.full(len(z), -1)
    with np.load(centers_file) as bank:
        for c in np.unique(coarse):
            idx = np.flatnonzero(coarse == c)
            pred[idx] = (z[idx] @ bank[str(c)].T).argmax(1)
    assert pred.min() >= 0
    return pred
