"""Paired representation and readout comparisons. Count estimates shared within seed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lsgen.data.splits import load_split
from lsgen.utils import load_config
from validate import ROOT, coarse, features, assign, score
from metrics.eval.score import detail
from forest import learn


def mix(bank, weights):
    if len(weights) == 1:
        return bank[next(iter(weights))]
    return tuple(normalize(np.column_stack([bank[key][i]*w for key, w in weights.items()]))
                 for i in [0, 1])


def run(config, labels):
    cfg = load_config(config)
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    data = load_config(paths["data_config"])
    ids = [load_split(Path(data["data_root"]) / "splits", s, labels=labels) for s in ("train", "val")]
    train, val = [coarse(data, labels, names) for names in ids]
    out = ROOT / "results" / Path(config).stem / labels
    out.mkdir(exist_ok=True, parents=True)
    job = os.getenv("SLURM_JOB_ID")
    provenance = dict(config=cfg, paths=paths, job=job, git=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        code={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ROOT.rglob("*.py")})
    (out / "run.json").write_text(json.dumps(provenance, indent=2))
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])

    def load(source, seed):
        name = paths["features"][source].format(seed=seed)
        return tuple(features(Path(data["derived_root"]), name, s, names)
                     for s, names in zip(("train", "val"), ids))

    original = load("dino", 0)
    full_train, full_ids = train, ids[0]
    results, details = [], []
    for seed in cfg["seeds"]:
        dino = original
        if "retain" in cfg:
            rng = np.random.default_rng(seed)
            keep = np.sort(np.concatenate([rng.choice(i, round(len(i)*cfg["retain"]), replace=False)
                                          for i in [np.flatnonzero(full_train == c) for c in np.unique(full_train)]]))
            train, ids[0] = full_train[keep], np.array(full_ids)[keep].tolist()
            dino = original[0][keep], original[1]
        bank = {"dino": dino}
        if "retain" not in cfg:
            bank["ksub"] = load("ksub", seed)
        if "joint" in cfg:
            from joint import joint
            bank["joint"], counts = joint(dino, bank["ksub"], train, seed, workers, cfg["forest"], **cfg["joint"])
        elif cfg.get("ablate"):
            from distill import ablate
            _, _, counts = learn(*dino, train, seed, workers, targets_only=True, **cfg["forest"])
            ablate(bank, train, counts, seed, workers)
        elif "distill" in cfg:
            from distill import distill
            _, _, counts = learn(*dino, train, seed, workers, targets_only=True, **cfg["forest"])
            flip = load("flip", seed)
            bank["tta"] = tuple(normalize(z + f) for z, f in zip(dino, flip))
            for name, spec in cfg["distill"].items():
                bank[name] = distill(mix(bank, spec["base"]), train, counts, seed, workers, **spec["params"])
        elif "context" in cfg:
            from context import contextual
            targets, scale, counts = learn(*dino, train, seed, workers, targets_only=True, **cfg["forest"])
            for name, spec in cfg["context"].items():
                base = mix(bank, spec["base"])
                bank[name] = contextual(base, targets, len(counts), scale, spec)
        else:
            a, b, counts = learn(*dino, train, seed, workers, **cfg["forest"])
            bank["forest"] = a, b
        for method, weights in cfg["methods"].items():
            x, q = mix(bank, weights)
            for name, readout in cfg["readouts"].items():
                start = time.time()
                assignments = Parallel(n_jobs=workers)(
                    delayed(assign)(x[train == c], q[val == c], k, seed, readout) for c, k in counts.items())
                pred = np.full(len(q), -1)
                for c, p in zip(counts, assignments):
                    pred[val == c] = p
                assert pred.min() >= 0
                result = pd.DataFrame(score(data, labels, ids[1], x, q, train, val, pred, counts))
                if "joint" in cfg and name == "kmeans":
                    from metrics.eval.score import probe
                    probes = pd.DataFrame(probe(data, labels, ids, train, val, x, q, workers))
                    probes.to_csv(out / f"probe_{seed}.csv", index=False)
                samples = detail(data, labels, ids, train, val, pred, x, q)
                tags = dict(method=method, readout=name, seed=seed)
                print(seed, method, name, round(time.time()-start, 1), result.mean().round(4).to_dict())
                results.append(result.assign(**tags))
                details.append(samples.assign(**tags))
                pd.concat(results).to_csv(out / "scores.csv", index=False)
                pd.concat(details).to_csv(out / "assignments.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.config, args.labels)
