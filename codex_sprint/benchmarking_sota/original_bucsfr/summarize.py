"""Saved seed means and paired parent intervals comparing two representations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lsgen.utils import load_config, sha256_file

ROOT = Path(__file__).resolve().parent
CFG = load_config(ROOT / "experiment.yaml")
METRICS = ["acc", "ap", "coverage", "coarse", "recall1", "acc_oracle", "d01", "d12",
           "var_ratio", "pr_subclass", "ari_seeds", "ari_boot"]


def summarize(dataset):
    parts, retrieval = [], []
    for seed in CFG["seeds"]:
        folder = ROOT / "runs" / dataset / f"s{seed}"
        manifest = json.loads((folder/"verified.json").read_text())
        for name in ("classes.csv", "global.csv"):
            assert sha256_file(folder/name) == manifest["hashes"][name]
        rows = pd.read_csv(folder/"classes.csv")
        assert rows.seed.eq(seed).all() and rows.dataset.eq(dataset).all()
        assert rows.groupby("make_id").method.nunique().eq(4).all()
        assert np.isfinite(rows[METRICS]).all().all()
        parts.append(rows)
        retrieval.append(pd.read_csv(folder/"global.csv"))
    dest = ROOT / "runs" / dataset
    rows = pd.concat(parts)
    assert not rows.duplicated(["seed", "method", "make_id"]).any()
    seeds = rows.groupby(["method", "seed"])[METRICS].mean()
    seeds.to_csv(dest/"seeds.csv")
    average = seeds.groupby(level=0).mean()
    average.join(seeds.groupby(level=0).std().add_suffix("_sd")).to_csv(dest/"summary.csv")
    global_mean = pd.concat(retrieval).drop(columns=["seed","dataset"]).groupby("method").mean()
    global_mean.to_csv(dest/"global.csv")
    paired = []
    rng = np.random.default_rng(0)
    for metric in METRICS:
        table = rows.pivot_table(index="make_id", columns="method", values=metric)
        diff = (table.pooled_joint - table["BuCSFR ResNet-50"]).to_numpy()
        draws = rng.choice(diff, (10000, len(diff))).mean(1)
        lo, hi = np.quantile(draws, [.025, .975])
        paired.append(dict(metric=metric, difference=diff.mean(), low=lo, high=hi))
    intervals = pd.DataFrame(paired)
    intervals.to_csv(dest/"paired.csv", index=False)
    return [f"## {dataset}", "", average.to_markdown(floatfmt=".4f"), "",
            "Global test retrieval, averaged over queries then seeds.", "",
            global_mean.to_markdown(floatfmt=".4f"), "", "Joint pooled minus BuCSFR, paired 95% parent intervals.",
            "", intervals.to_markdown(index=False, floatfmt=".4f"), ""]


if __name__ == "__main__":
    lines = ["# Released BuCSFR ResNet-50 and sprint references", "",
             "All accuracies and retrieval scores are fractions. Average parents before seeds except for global retrieval. "
             "The sprint exclusions remove conflicting images. ACC uses training Ward counts. ACC oracle and R5 supply true K only in evaluation. "
             "The supervised ImageNet initializer overlaps the BREEDS labels. The encoders, image preprocessing and prior supervision differ. "
             "See the [protocol](README.md) for all differences.", ""]
    for label in CFG["datasets"]:
        lines += summarize(label)
    (ROOT/"RESULTS.md").write_text("\n".join(lines))
