"""Audit fitted counts and independently replay validation queries from saved maps."""
from pathlib import Path

import json
import numpy as np
import pandas as pd

from common import settings, ROOT, inputs
from inference import project, assign_saved
from validate import features
from lsgen.utils import load_config


def counts_table(task):
    _, seed, paths, recipe, _, out = settings(task)
    est = json.loads((out / "estimate.json").read_text())
    # Historical K appears only in this post-fit diagnostic.
    reference = pd.read_csv(paths["pooled_counts"], usecols=["make_id", "K_c"])
    k = reference.drop_duplicates().set_index("make_id").K_c.sort_index().to_numpy()
    a, b = np.array(est["counts"]), np.array(est["pooled"])
    return pd.DataFrame(dict(dataset=recipe["labels"], seed=seed, make_id=np.arange(len(k)),
                             reference=k, ward=a, pooled=b, ward_mae=abs(a-k), pooled_mae=abs(b-k),
                             same=(a == b), exact=(a == k), fallback=est["fallback"], mass=est["mass"]))


def replay(task):
    _, seed, _, recipe, data, out = settings(task)
    path = out / "pilot"
    size = recipe["crop"].split("_")[-1]
    encoder = f'ksub_a2f{recipe["tag"]}_s{seed}_{size}'
    ids, dino, coarse = inputs(data, recipe, "val")
    ksub = features(Path(data["derived_root"]), encoder, "val", ids)
    saved = pd.read_csv(path / "assignments.csv.gz", dtype={"id": str})
    for method in ["pooled_joint", "conditional", "shuffled"]:
        actual = saved[saved.method == method].set_index("id").loc[ids].pred.to_numpy()
        z = project(dino, ksub, path / f"{method}_maps.npz")
        assert np.isfinite(z).all()
        pred = assign_saved(z, coarse, path / f"{method}_centers.npz")
        print(recipe["labels"], seed, method, "replay", (actual == pred).mean())
        np.testing.assert_array_equal(pred, actual)


if __name__ == "__main__":
    cfg = load_config(ROOT / "configs/experiment.yaml")
    n = len(cfg["datasets"])
    tasks = range(n * len(cfg["seeds"]))
    table = pd.concat([counts_table(i) for i in tasks])
    table.to_csv(ROOT / "results/counts.csv", index=False)
    agg = table.groupby("dataset")[["ward_mae", "pooled_mae", "same", "exact", "fallback"]].mean()
    agg.to_csv(ROOT / "results/count_summary.csv")
    print(agg.to_string())
    for i in tasks:
        if i % n < 2:
            replay(i)
