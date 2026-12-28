"""Stress-test scale estimates with training resamples and an isotropic null."""
import argparse
from pathlib import Path
import os
import subprocess
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import normalize

from lsgen.data.splits import load_split
from lsgen.utils import load_config
from validate import ROOT, coarse, features
from mass import branches, mass_mode


def stress(x, groups, sample, seed, cfg):
    assert sample in ("uniform", "skew", "null", "permuted")
    rng = np.random.default_rng(seed)
    rates = np.full(len(groups), cfg["fraction"])
    if sample == "skew":
        rates = rng.permutation(np.linspace(.4, 1, len(groups)))
    indices = [rng.choice(i, round(len(i)*p), replace=False) for i, p in zip(groups, rates)]
    forest = []
    for i in indices:
        z = x[i] if sample != "null" else normalize(rng.standard_normal((len(i), x.shape[1]), dtype="f"))
        if sample == "permuted":
            z = normalize(rng.permuted(z, axis=0))
        forest.append(branches(z, "full"))
    result = []
    for width in cfg["widths"]:
        for power in cfg["powers"]:
            scale = mass_mode(forest, width, power)
            local = [mass_mode([tree], width, power) for tree in forest]
            for c, i in enumerate(indices):
                result.append(dict(sample=sample, seed=seed, width=width, power=power, mass=scale,
                                   local_k=max(1, round(len(i)/local[c])), make_id=c, n=len(i), k=max(1, round(len(i)/scale))))
    print(sample, seed, flush=True)
    return result


def run(labels, config):
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    data = load_config(paths["data_config"])
    cfg = load_config(config)
    ids = load_split(Path(data["data_root"]) / "splits", "train", labels=labels)
    train = coarse(data, labels, ids)
    x = features(Path(data["derived_root"]), paths["features"]["dino"], "train", ids)
    groups = [np.flatnonzero(train == c) for c in np.unique(train)]
    assert np.array_equal(np.arange(len(groups)), np.unique(train))
    results = Parallel(n_jobs=int(os.environ["SLURM_CPUS_PER_TASK"]))(
        delayed(stress)(x, groups, s, seed, cfg) for s in cfg["samples"] for seed in cfg["seeds"])
    out = ROOT / "results" / Path(config).stem / labels
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame([r for batch in results for r in batch]).to_csv(out / "counts.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(config=cfg, paths=paths, job=os.getenv("SLURM_JOB_ID"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    run(args.labels, args.config)
