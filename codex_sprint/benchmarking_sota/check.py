"""Small integration checks without held-out data."""
from pathlib import Path
import numpy as np
from common import settings, inputs
from discovery import discover
from lsgen.utils import load_config

cfg = load_config(Path(__file__).parent / "configs/phase_b.yaml")
_, seed, _, recipe, data, old = settings(0)
tr, x, y = inputs(data, recipe, "train")
z = x[y == np.bincount(y).argmax()]
for method in cfg["discovery"]:
    print("Checking", method)
    pred, count, noise = discover(method, z[:-10], z[-10:], seed, cfg[method])
    assert len(pred) == 10 and count > 0 and min(pred) >= 0
    print(method, count, noise)
