import sys
from pathlib import Path
import tempfile
import numpy as np
from sklearn.preprocessing import normalize
from lsgen.utils import load_config
from heads import train, predict

cfg = load_config(Path(__file__).parent / "configs/phase_b.yaml")
cfg.update(epochs=2, batch=64)
cfg["bucsfr"].update(warmup=1, initial=5)
cfg["falcon"].update(solve_every=2)
x = normalize(np.random.default_rng(1).normal(size=(320, 1024)).astype("f"))
y = np.arange(len(x)) % 4
for method in cfg["heads"]:
    with tempfile.TemporaryDirectory() as tmp:
        model, state = train(method, x[:256], y[:256], 12, 0, cfg, Path(tmp), "cpu" if "--cpu" in sys.argv else "cuda")
        pair, own = predict(method, model, state, x[:256], x[256:], y[256:])
        for z in pair:
            np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
        if own:
            assert len(own[0]) == 64 and min(own[1]) >= 1
        print("passed", method)
