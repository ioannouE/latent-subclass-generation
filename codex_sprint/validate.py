"""Fit on train and evaluate held-out assignments on validation only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lsgen.data.splits import load_split
from lsgen.utils import load_config

ROOT = Path(__file__).resolve().parent
from geometry import refine
from mass import infer
from forest import learn
from metrics.eval.score import coarse, score


def features(base, encoder, split, ids):
    frame = pd.read_csv(base / "features" / encoder / f"{split}.csv", engine="pyarrow")
    frame.index = frame.pop("filename").str[:-4]
    assert frame.index.is_unique and len(set(ids)) == len(ids)
    return normalize(frame.loc[ids].to_numpy(dtype=np.float32))


def pooled(path, seed):
    df = pd.read_csv(path, usecols=["make_id", "estimator", "seed", "k"])
    return df[(df.estimator == "sil_pool") & (df.seed == seed)].set_index("make_id").k.to_dict()


def assign(x, q, k, seed, readout="kmeans"):
    if isinstance(readout, dict):
        from partition import search
        return search(x, q, k, seed, **readout)
    if readout == "diffusion":
        from lsgen.eval.clustering import diffusion_fit
        from lsgen.eval.representation import cluster_space
        labels = diffusion_fit(cluster_space(x, np.zeros(len(x)), seed=seed), k, seed)
    elif readout == "ward":
        from sklearn.cluster import AgglomerativeClustering
        labels = AgglomerativeClustering(k).fit_predict(x)
    else:
        assert readout == "kmeans"
        labels = None
    if labels is not None:
        centers = np.stack([x[labels == j].mean(0) for j in np.unique(labels)])
        return (q @ normalize(centers).T).argmax(1)
    centers = KMeans(k, n_init=10, random_state=seed).fit(x).cluster_centers_
    return (q @ normalize(centers).T).argmax(1)


def run(config, labels):
    cfg = load_config(config)
    paths = load_config(ROOT / "configs/data.yaml")[labels]
    data = load_config(paths["data_config"])
    ids = [load_split(Path(data["data_root"]) / "splits", s, labels=labels) for s in ("train", "val")]
    train, val = [coarse(data, labels, names) for names in ids]
    print(labels, len(train), len(val))
    out = ROOT / "results" / Path(config).stem / labels
    out.mkdir(exist_ok=True, parents=True)
    job = os.getenv("SLURM_JOB_ID")
    provenance = dict(config=cfg, paths=paths, job=job, git=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip())
    (out / "run.json").write_text(json.dumps(provenance, indent=2))
    rows = []
    workers = int(os.getenv("SLURM_CPUS_PER_TASK", 1))
    prev = None
    for method in cfg["methods"]:
        opts = cfg["methods"][method] if isinstance(cfg["methods"], dict) else None
        for seed in cfg["seeds"]:
            start = time.time()
            params = dict(opts or {})
            source = params.pop("source", method if opts is None else "dino")
            readout = params.pop("readout", "kmeans")
            forest = params.pop("forest", None)
            mass = params.pop("mass", None)
            name = paths["features"][source].format(seed=seed)
            if name != prev:
                raw, query = [features(Path(data["derived_root"]), name, s, names)
                        for s, names in zip(("train", "val"), ids)]
                prev = name
            with threadpool_limits(1):
                x, q = (raw, query) if opts is None else refine(raw, query, train, **params)
                if forest is not None:
                    forest = dict(forest)
                    fixed = pooled(paths["counts"], seed) if forest.pop("pool", False) else None
                    x, q, counts = learn(x, q, train, seed, workers, fixed=fixed, **forest)
                elif mass is not None:
                    scale, counts = infer(x, train, **mass)
                    print(method, "mass", scale, list(counts.values()))
                    if max(counts.values()) > 120:
                        print("reject fine partition")
                        continue
                else:
                    counts = pooled(paths["counts"], seed)
            assert set(counts) == set(train) == set(val)
            with threadpool_limits(1):
                clusters = Parallel(n_jobs=workers, prefer="processes")(
                    delayed(assign)(x[train == c], q[val == c], k, seed, readout) for c, k in counts.items())
            pred = np.full(len(q), -1)
            for c, p in zip(counts, clusters):
                pred[val == c] = p
            assert pred.min() >= 0
            with threadpool_limits(1):
                result = pd.DataFrame(score(data, labels, ids[1], x, q, train, val, pred, counts))
            print(method, seed, round(time.time()-start, 1), result.mean().round(4).to_dict())
            rows.append(result.assign(method=method, seed=seed))
            pd.concat(rows).to_csv(out / "scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    run(args.config, args.labels)
