"""One array task per dataset, seed and method."""
import os
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from common import settings, inputs
from discovery import discover
from evaluate import evaluate_pair
from inference import assign_saved
from lsgen.utils import load_config, provenance, sha256_file, write_json
from metrics.eval.score import detail, score

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/phase_b.yaml"


def run(group, index):
    cfg = load_config(CONFIG)
    pos, task = divmod(index, len(cfg["datasets"]) * len(cfg["seeds"]))
    method = cfg[group][pos]
    base, seed, _, recipe, data, old = settings(task)
    assert all(cfg[key] == base[key] for key in ("datasets", "seeds"))
    label = recipe["labels"]
    if label == "maskcon_new":
        for key, values in cfg["cars"].items():
            cfg[key].update(values)
    out = ROOT / "results" / label / f"s{seed}" / method
    out.mkdir(exist_ok=True, parents=True)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    print(label, seed, method, cfg[method])
    tr, x, y = inputs(data, recipe, "train")
    with np.load(old / "trees.npz") as tree:
        assert np.array_equal(tree["ids"], tr) and np.array_equal(tree["y"], y)
        counts = dict(enumerate(tree["counts"].tolist()))
    manifest = dict(**provenance(cfg, seed), method=method, dataset=label, recipe=recipe,
                    job=os.environ["SLURM_JOB_ID"], trees=sha256_file(old / "trees.npz"),
                    code={p.name: sha256_file(p) for p in ROOT.glob("*.py")}, readout=base["readout"])
    if group == "heads":
        from heads import train, predict
        model, state = train(method, x, y, sum(counts.values()), seed, cfg, out)
        manifest["head"] = sha256_file(out / "head.pt")
    te, q, parent = inputs(data, recipe, cfg["split"])
    assert not set(tr).intersection(te) and set(parent) == set(y)
    tables = []
    if group == "heads":
        pair, own = predict(method, model, state, x, q, parent)
        centers = out / "centers.npz"
        table, samples = evaluate_pair(data, label, (tr, te), y, parent, pair, counts, seed,
                                       workers, base["readout"], centers)
        np.testing.assert_array_equal(assign_saved(pair[1], parent, centers), samples.set_index("id").loc[te].pred)
        samples.to_csv(out / "ward.csv.gz", index=False)
        tables.append(table.assign(method=method + "_ward"))
    else:
        pair = x, q
        results = Parallel(n_jobs=workers, verbose=10)(
            delayed(discover)(method, x[y == c], q[parent == c], seed, cfg[method]) for c in counts)
        pred = np.full(len(q), -1)
        for c, (p, _, _) in enumerate(results):
            pred[parent == c] = p
        own = pred, [int(k) for _, k, _ in results]
        manifest["noise"] = [noise for _, _, noise in results]
    if own is not None:
        pred, sizes = own
        assert min(pred) >= 0 and min(sizes) >= 1 and len(sizes) == len(counts)
        table = pd.DataFrame(score(data, label, te, *pair, y, parent, pred, dict(enumerate(sizes))))
        samples = detail(data, label, (tr, te), y, parent, pred, *pair)
        samples.to_csv(out / "own.csv.gz", index=False)
        if group == "heads":
            table = table.join(samples.groupby("make_id")[["ap", "retrieval"]].mean(), on="make_id")
        tables.append(table.assign(method=method + "_own"))
    rows = pd.concat(tables).assign(seed=seed, dataset=label)
    assert np.isfinite(rows.acc).all()
    rows.to_csv(out / "scores.csv", index=False)
    write_json(out / "run.json", dict(**manifest, scores=sha256_file(out / "scores.csv")))
    print("complete", method, len(rows))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
