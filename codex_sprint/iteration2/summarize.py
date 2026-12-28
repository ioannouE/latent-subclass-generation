"""Recompute the aggregate from complete, independently verifiable score files only."""
import argparse
import json

import numpy as np
import pandas as pd

from common import ROOT, settings
from lsgen.utils import load_config, sha256_file

KEY = ["dataset", "method"]
METRICS = ["acc", "ap", "coverage", "coarse", "recall1", "ari", "nmi", "d01", "d12",
           "spread", "var_ratio", "pr_subclass", "retrieval", "k_error", "occupied", "k"]


def read_run(task, stage):
    cfg, seed, _, recipe, _, folder = settings(task)
    run = json.loads((folder / f"{stage}.json").read_text())
    estimate = json.loads((folder / "estimate.json").read_text())
    path = folder / stage
    assert run["seed"] == seed and run["task"] == task
    assert run["split"] == ("test" if stage == "test" else "val")
    assert run["tree_hash"] == sha256_file(folder / "trees.npz")
    assert run["score_hash"] == sha256_file(path / "scores.csv")
    if stage in ("test", "val"):
        train = json.loads((folder / "train.json").read_text())
        assert train["epochs"] == 100 and train["head_sha256"] == sha256_file(folder / "head.pt")
        assert run["methods"] == cfg["methods"]
    table = pd.read_csv(path / "scores.csv")
    assignments = pd.read_csv(path / "assignments.csv.gz", dtype={"id": str})
    assert table.method.unique().tolist() == run["methods"]
    assert np.isfinite(table[METRICS]).all().all()
    assert not table.duplicated(["method", "make_id"]).any()
    assert assignments.groupby("method").id.nunique().eq(run["queries"]).all()
    assert len(assignments) == run["queries"] * len(run["methods"])
    assert assignments.groupby("id").fine.nunique().eq(1).all()
    assert table.groupby("make_id").k.nunique().eq(1).all()
    np.testing.assert_array_equal(table.groupby("make_id").k.first(), estimate["counts"])
    query_means = assignments.groupby(["method", "make_id"])[["hit", "ap"]].mean()
    reference = table.set_index(["method", "make_id"]).sort_index()
    np.testing.assert_allclose(query_means.values, reference[["acc", "ap"]].values, atol=1e-7)
    return table.assign(dataset=recipe["labels"], fallback=estimate["fallback"], mass=estimate["mass"])


def contrasts(group, stage):
    rng = np.random.default_rng(42)
    pairs = [("pooled_joint", "pooled_concat")]
    if stage == "scale":
        pairs = [("estimated", "half"), ("estimated", "double"), ("estimated", "permuted")]
    elif stage == "pilot":
        pairs += [("conditional", "pooled_joint"), ("pooled_joint", "shuffled")]
    else:
        pairs += [("ward", "pooled"), ("ward_concat", "pooled_concat"), ("ward_joint", "pooled_joint"),
                  ("ward_joint", "ward_concat"), ("ward_joint", "dino"), ("conditional", "ward_joint"),
                  ("ward_joint", "shuffled")]
    result = []
    for dataset, data in group.groupby("dataset"):
        for method, baseline in pairs:
            a = data[data.method == method].set_index("make_id")
            b = data[data.method == baseline].set_index("make_id")
            delta = a[METRICS] - b[METRICS]
            samples = rng.integers(len(delta), size=(10000, len(delta)))
            lo, hi = np.quantile(delta.to_numpy()[samples].mean(1), [.025, .975], axis=0)
            for column, low, high in zip(METRICS, lo, hi):
                result.append(dict(dataset=dataset, method=method, baseline=baseline, metric=column,
                                   delta=delta[column].mean(), low=low, high=high,
                                   positive=int((delta[column] > 0).sum()), parents=len(delta)))
    return pd.DataFrame(result)


def run(stage):
    cfg = load_config(ROOT / "configs/experiment.yaml")
    n = len(cfg["datasets"])
    tasks = [i for i in range(n*len(cfg["seeds"])) if stage == "test" or i % n < 2]
    output = ROOT / "results" / f"summary_{stage}"
    output.mkdir(exist_ok=True, parents=True)
    data = pd.concat([read_run(i, stage) for i in tasks], ignore_index=True)
    group = data.groupby(KEY + ["make_id"])[METRICS].mean().reset_index()
    scores = data.groupby(KEY + ["seed"])[METRICS + ["fallback", "mass"]].mean().reset_index()
    stats = scores.groupby(KEY)[METRICS + ["fallback"]].mean()
    for col in ["acc", "ap", "coverage"]:
        stats[col + "_std"] = scores.groupby(KEY)[col].std()
    assert scores.groupby(KEY).size().eq(len(cfg["seeds"])).all()
    scores.to_csv(output / "seeds.csv", index=False)
    group.to_csv(output / "classes.csv", index=False)
    stats.to_csv(output / "summary.csv")
    paired = contrasts(group, stage)
    paired.to_csv(output / "paired.csv", index=False)
    view = stats[["acc", "ap", "coverage", "ari", "coarse", "recall1", "d01", "d12", "pr_subclass", "k_error"]]
    report = [f"# Iteration 2 · {stage}", "",
              "Each row averages coarse classes equally, then three seeds. Values are fractions. "
              "AP ranks the training gallery within each query's coarse class. The same training-derived "
              "counts apply across representations. Exclusions follow the repository split loader.", "",
              view.reset_index().to_markdown(index=False, floatfmt=".4f"), "",
              "## Paired differences", "",
              "Method minus baseline after averaging seeds. Bounds resample coarse classes with replacement "
              "10,000 times and do not adjust for multiple comparisons.", "",
              paired[paired.metric.isin(["acc", "ap"])].to_markdown(index=False, floatfmt=".4f"), "",
              "## Fraction of seeds using fallback counts", "",
              scores.groupby(["dataset", "seed"]).fallback.first().unstack().to_markdown(), ""]
    (output / "REPORT.md").write_text("\n".join(report))
    print(view.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["test", "val", "pilot", "scale"])
    run(parser.parse_args().stage)
