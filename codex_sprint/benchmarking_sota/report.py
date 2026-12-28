"""Verify all tasks and compare macro scores to the fixed iteration 2 reference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lsgen.utils import load_config, sha256_file

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
METRICS = ["acc", "ap", "ari", "nmi", "coverage", "macro_recall", "k_error", "occupied",
           "coarse", "recall1", "d01", "d12", "var_ratio", "pr_subclass"]


def collect(cfg):
    for dataset in cfg["datasets"]:
        for seed in cfg["seeds"]:
            path = Path(dataset) / f"s{seed}"
            old = ROOT.parent / "iteration2/results" / path
            ref = pd.read_csv(old / "test/scores.csv")
            ward = ref[ref.method == "dino"].set_index("make_id").k
            yield ref[ref.method.isin(["dino", "pooled_concat", "pooled_joint", "ward_joint"])].assign(dataset=dataset)
            for method in cfg["heads"] + cfg["discovery"]:
                folder = OUT / path / method
                manifest = json.loads((folder / "run.json").read_text())
                assert manifest["trees"] == sha256_file(old / "trees.npz")
                assert manifest["scores"] == sha256_file(folder / "scores.csv")
                rows = pd.read_csv(folder / "scores.csv")
                assert (rows.seed == seed).all() and (rows.dataset == dataset).all()
                kinds = ["ward"] if method in cfg["heads"] else ["own"]
                if method in ("bucsfr", "falcon"):
                    kinds.append("own")
                assert set(rows.method) == {method + "_" + kind for kind in kinds}
                for kind in kinds:
                    table = rows[rows.method == method + "_" + kind].set_index("make_id").sort_index()
                    assert table.index.equals(ward.sort_index().index)
                    if kind == "ward":
                        np.testing.assert_array_equal(table.k, ward.sort_index())
                    query = pd.read_csv(folder / f"{kind}.csv.gz")
                    assert query.id.is_unique
                    means = query.groupby("make_id")[["hit", "ap"]].mean()
                    np.testing.assert_allclose(means.hit, table.acc)
                    if method in cfg["heads"]:
                        np.testing.assert_allclose(means.ap, table.ap)
                yield rows


def contrasts(rows, draws):
    rng = np.random.default_rng(0)
    for dataset, frame in rows.groupby("dataset"):
        for metric in ("acc", "ap", "coverage", "k_error"):
            table = frame.pivot_table(index="make_id", columns="method", values=metric)
            assert not table.isna().any().any()
            indices = rng.integers(len(table), size=(draws, len(table)))
            for method in table:
                if method == "pooled_joint":
                    continue
                diff = (table.pooled_joint - table[method]).to_numpy()
                lo, hi = np.quantile(diff[indices].mean(1), [.025, .975])
                yield dict(dataset=dataset, metric=metric, comparator=method, delta=diff.mean(), lo=lo, hi=hi)


if __name__ == "__main__":
    cfg = load_config(ROOT / "configs/phase_b.yaml")
    rows = pd.concat(collect(cfg), ignore_index=True)
    keys = ["dataset", "method", "seed"]
    assert not rows.duplicated(keys + ["make_id"]).any()
    rows.to_csv(OUT / "classes.csv", index=False)
    seeds = rows.groupby(keys)[METRICS].mean().reset_index()
    seeds.to_csv(OUT / "seeds.csv", index=False)
    grouped = seeds.groupby(keys[:2])[METRICS]
    summary = grouped.mean().join(grouped.std().add_suffix("_sd"))
    summary.to_csv(OUT / "summary.csv")
    pd.DataFrame(contrasts(rows, cfg["bootstrap"])).to_csv(OUT / "paired.csv", index=False)
    print(summary[["acc", "ap", "coverage", "k_error"]].to_string())
