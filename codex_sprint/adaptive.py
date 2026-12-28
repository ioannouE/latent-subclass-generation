"""Can persistence peaks support different image counts in different coarse classes?"""
import argparse
import json
import os
from pathlib import Path
import subprocess

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from lsgen.data.splits import load_split
from lsgen.utils import load_config
from forest import make_tree, persistence
from validate import ROOT, coarse, features


def profile(tree, grid, width):
    size, lifetime = persistence(tree)
    # A branch votes for its size, proportionally to its relative lifetime squared.
    weight = size * lifetime**2
    distance = np.log(size[:, None] / grid) / width
    return (weight @ np.exp(-.5 * distance**2)) / max(weight.sum(), 1e-12)


def density(z, seed, cfg, grid):
    return np.mean([profile(make_tree(z, seed*cfg["trees"]+i, cfg["fraction"]), grid, cfg["width"])
                    for i in range(cfg["trees"])], axis=0)


def estimates(d, n, grid):
    shared = d.mean(0)
    mass = grid[shared.argmax()]
    if mass < 3:
        # Abstain when global evidence is concentrated on pairs.
        return {"abstain": np.full(len(n), np.nan)}
    sizes = {"global": np.full(len(n), mass), "individual": grid[d.argmax(1)]}
    for sigma in [.15, .35, .7]:
        prior = np.exp(-.5 * (np.log(grid/mass) / sigma)**2)
        sizes[f"shrink_{sigma}"] = grid[(d * prior).argmax(1)]
    # If peaks agree, pool. Otherwise allow a class to use its nearest strong mode.
    local = sizes["shrink_0.7"]
    dispersion = np.median(np.abs(np.log(local / mass)))
    sizes["adaptive"] = sizes["global"] if dispersion < .12 else local
    return {key: np.maximum(1, np.rint(n / s)) for key, s in sizes.items()}


def run(labels, config):
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    data = load_config(paths["data_config"])
    cfg = load_config(config)
    ids = load_split(Path(data["data_root"]) / "splits", "train", labels=labels)
    train = coarse(data, labels, ids)
    x = features(Path(data["derived_root"]), paths["features"]["dino"], "train", ids)
    groups = [np.flatnonzero(train == c) for c in np.unique(train)]
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    grid = np.geomspace(2, max(map(len, groups)), 512)
    rows = []
    out = ROOT / "results/adaptive" / labels
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(json.dumps(dict(config=cfg, paths=paths, job=os.getenv("SLURM_JOB_ID"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))
    for sample in cfg["samples"]:
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            rates = np.full(len(groups), .8)
            if sample == "skew":
                rates = rng.permutation(np.linspace(.4, 1, len(groups)))
            indices = [rng.choice(i, round(len(i)*p), replace=False) for i, p in zip(groups, rates)]
            n = np.array(list(map(len, indices)))
            bank = [x[i] for i in indices]
            if sample == "permuted":
                bank = [rng.permuted(z, axis=0) for z in bank]
            curves = Parallel(n_jobs=workers)(delayed(density)(z, seed, cfg, grid) for z in bank)
            counts = estimates(np.array(curves), n, grid)
            print(sample, seed, list(counts.values())[0])
            for method, ks in counts.items():
                for c, k in zip(np.unique(train), ks):
                    rows.append(dict(sample=sample, seed=seed, method=method, make_id=c, k=k))
            pd.DataFrame(rows).to_csv(out / "counts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    run(args.labels, args.config)
