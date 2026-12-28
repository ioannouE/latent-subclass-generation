"""Repeat the repository's exact coarse imbalance subsampling for Ward estimators."""
from pathlib import Path
import json
import os
import subprocess
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from adaptive import density, estimates
from lsgen.data.splits import load_split
from lsgen.utils import load_config
from validate import ROOT, assign, coarse, features, score


def run(labels):
    cfg = load_config(ROOT / "configs/tail.yaml")
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    data = load_config(paths["data_config"])
    ids = [load_split(Path(data["data_root"]) / "splits", s, labels=labels) for s in ("train", "val")]
    y, val = [coarse(data, labels, names) for names in ids]
    raw, q = [features(Path(data["derived_root"]), paths["features"]["dino"], s, names)
              for s, names in zip(("train", "val"), ids)]
    classes = np.unique(y)
    assert np.array_equal(classes, np.arange(len(classes)))
    out = ROOT / "results/tail" / labels
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(json.dumps(dict(config=cfg, paths=paths, job=os.getenv("SLURM_JOB_ID"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))
    rows = []
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        keep = rng.uniform(size=len(y)) < rng.uniform(*cfg["class_keep"], len(classes))[y]
        train, x = y[keep], raw[keep]
        n = np.bincount(train)
        grid = np.geomspace(2, n.max(), 512)
        d = Parallel(n_jobs=workers)(delayed(density)(x[train == c], seed, cfg, grid) for c in classes)
        choices = estimates(np.array(d), n, grid)
        for method in ["global", "adaptive", "shrink_0.7"]:
            counts = dict(zip(classes, choices[method].astype(int)))
            parts = Parallel(n_jobs=workers)(delayed(assign)(x[train == c], q[val == c], k, seed)
                                             for c, k in counts.items())
            pred = np.full(len(q), -1)
            for c, p in zip(classes, parts):
                pred[val == c] = p
            assert pred.min() >= 0
            result = pd.DataFrame(score(data, labels, ids[1], x, q, train, val, pred, counts))
            print(seed, method, result.acc.mean(), result.k_error.mean())
            rows.append(result.assign(method=method, seed=seed, n_train=n))
            pd.concat(rows).to_csv(out / "scores.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
