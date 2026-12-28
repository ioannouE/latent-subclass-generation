"""Frozen readout on the official held-out split. Queries never participate in a fit."""
import argparse
import gc
import os
from pathlib import Path
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import torch

from common import settings, inputs, record
from lsgen.methods.repr.ksub.model import head
from lsgen.utils import sha256_file
from metrics.eval.score import detail, score
from predict import concatenate, train_targets, transform
from validate import features


def assign(x, q, k, seed, n_init):
    centers = normalize(KMeans(k, n_init=n_init, random_state=seed).fit(x).cluster_centers_)
    return (q @ centers.T).argmax(1), centers


def evaluate_pair(data, labels, ids, y, query, pair, counts, seed, workers, readout, path):
    x, q = pair
    assert np.isfinite(x).all() and np.isfinite(q).all()
    assert set(counts) == set(y) == set(query)
    parts = Parallel(n_jobs=workers)(
        delayed(assign)(x[y == c], q[query == c], k, seed, **readout) for c, k in counts.items())
    pred = np.full(len(q), -1)
    for c, (p, _) in zip(counts, parts):
        pred[query == c] = p
    assert pred.min() >= 0
    np.savez(path, **{str(c): item[1] for c, item in zip(counts, parts)})
    result = pd.DataFrame(score(data, labels, ids[1], x, q, y, query, pred, counts))
    samples = detail(data, labels, ids, y, query, pred, x, q)
    by_class = samples.groupby("make_id")[["ap", "retrieval"]].mean()
    return result.join(by_class, on="make_id"), samples


def representations(dino, recipe, data, ids, split, y, cuts, counts, seed, workers, cfg, out, save, control):
    yield "dino", dino
    size = recipe["crop"].split("_")[-1]
    encoder = f'ksub_a2f{recipe["tag"]}_s{seed}_{size}'
    for name in (["pooled"] if control else ["pooled", "ward"]):
        if name == "pooled":
            pair = tuple(features(Path(data["derived_root"]), encoder, s, rows)
                         for s, rows in zip(("train", split), ids))
        else:
            state = torch.load(out / "head.pt", map_location="cpu", weights_only=True)
            assert state["seed"] == seed and state["labels"] == recipe["labels"]
            assert state["trees_sha256"] == sha256_file(out / "trees.npz")
            net = head(dino[0].shape[1], recipe["hidden"])
            net.load_state_dict(state["head"])
            net.eval()
            with torch.no_grad():
                pair = tuple(torch.cat([net(b) for b in torch.from_numpy(x).split(2048)]).numpy() for x in dino)
        yield name, pair
        base = concatenate(dino, pair)
        yield name + "_concat", base
        targets = train_targets(base, cuts, y, counts, seed, workers, cfg["head"])
        for variant in ["joint", "conditional", "shuffled"]:
            if name == "pooled" and variant != "joint" and not control:
                continue
            method = name + "_joint" if variant == "joint" else variant
            yield method, transform(dino, base, targets, y, seed, cfg["head"], variant, save / f"{method}_maps.npz")
        del targets, base, pair


def run(task, split, control):
    if control and split != "val":
        raise ValueError("Exploratory pooled-head controls use validation only")
    cfg, seed, _, recipe, data, out = settings(task)
    labels = recipe["labels"]
    save = out / ("pilot" if control else split)
    save.mkdir(exist_ok=True)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    (tr, x, y), (te, q, query) = [inputs(data, recipe, s) for s in ("train", split)]
    assert not set(tr).intersection(te)
    with np.load(out / "trees.npz") as tree:
        assert np.array_equal(tr, tree["ids"]) and np.array_equal(y, tree["y"])
        counts, cuts = dict(enumerate(tree["counts"].tolist())), tree["cuts"]
    rows, assignments = [], []
    for method, pair in representations((x, q), recipe, data, (tr, te), split, y, cuts, counts,
                                         seed, workers, cfg, out, save, control):
        start = time.time()
        print("Scoring", labels, seed, method, split, pair[0].shape)
        r, a = evaluate_pair(data, labels, (tr, te), y, query, pair, counts, seed, workers,
                             cfg["readout"], save / f"{method}_centers.npz")
        print(method, round(time.time()-start, 1), r[["acc", "coverage", "ap", "ari"]].mean().to_dict())
        rows.append(r.assign(method=method, seed=seed))
        assignments.append(a.assign(method=method, seed=seed))
        pd.concat(rows).to_csv(save / "scores.csv", index=False)
        del pair
        gc.collect()
    table = pd.concat(rows)
    expected = ["dino", "pooled", "pooled_concat", "pooled_joint", "conditional", "shuffled"] if control else cfg["methods"]
    assert table.method.unique().tolist() == expected
    assert len(table) == len(expected) * len(counts)
    pd.concat(assignments).to_csv(save / "assignments.csv.gz", index=False)
    record(task, save.name, split=split, train=len(tr), queries=len(te), methods=expected,
           tree_hash=sha256_file(out / "trees.npz"), score_hash=sha256_file(save / "scores.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    run(args.task, args.split, args.control)
