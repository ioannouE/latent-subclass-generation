"""Evaluation-only logistic probes after all representations have been frozen."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from lsgen.data.splits import load_split
from lsgen.utils import load_config
from validate import ROOT, coarse, features
from matched import mix
from forest import learn
from distill import distill
from metrics.eval.score import probe


def run(labels):
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    cfg = load_config(ROOT / "configs/probes.yaml")
    data = load_config(paths["data_config"])
    ids = [load_split(Path(data["data_root"]) / "splits", s, labels=labels) for s in ("train", "val")]
    train, val = [coarse(data, labels, names) for names in ids]
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    out = ROOT / "results/probes" / labels
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(json.dumps(dict(config=cfg, paths=paths, job=os.getenv("SLURM_JOB_ID"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))

    def load(source, seed):
        name = paths["features"][source].format(seed=seed)
        return tuple(features(Path(data["derived_root"]), name, s, names)
                     for s, names in zip(("train", "val"), ids))

    dino = load("dino", 0)
    rows = []
    for seed in cfg["seeds"]:
        a, b, counts = learn(*dino, train, seed, workers, **cfg["forest"])
        bank = {"dino": dino, "ksub": load("ksub", seed), "forest": (a, b)}
        bank["concat"] = mix(bank, {"dino": 1, "ksub": 1})
        bank["combined"] = mix(bank, {"forest": 1, "ksub": .7})
        bank["dual"] = distill(bank["concat"], train, counts, seed, workers, **cfg["distill"])
        for method, (x, q) in bank.items():
            if method == "dino" and seed:
                continue
            result = pd.DataFrame(probe(data, labels, ids, train, val, x, q, workers))
            print(seed, method, result.probe.mean())
            rows.append(result.assign(method=method, seed=seed))
            pd.concat(rows).to_csv(out / "scores.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
