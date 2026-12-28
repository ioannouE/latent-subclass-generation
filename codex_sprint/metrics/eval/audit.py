"""Check stored query-level data against summaries and quantify weak subclasses."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "results"


def audit(dataset):
    out = ROOT / "summary" / dataset
    reported = pd.read_csv(out / "summary.csv")
    records, per_class = [], {}
    for experiment, method in [("matched", "dino"), ("matched", "ksub"), ("matched", "concat"), ("joint", "joint")]:
        table = pd.read_csv(ROOT / experiment / dataset / "assignments.csv.gz", dtype={"id": str})
        table = table[(table.method == method) & (table.readout == "kmeans")]
        assert not table.duplicated(["seed", "id"]).any()
        assert table.groupby("id").seed.nunique().eq(3).all()
        expected = reported[(reported.method == method) & (reported.experiment == experiment)
                            & (reported.readout == "kmeans")].iloc[0]
        avg = table.groupby(["seed", "make_id"])[["hit", "ap"]].mean()
        np.testing.assert_allclose(avg.mean(), [expected.acc, expected.ap], atol=1e-8)
        per_class[method] = avg
        by_fine = table.groupby(["make_id", "fine"])[["hit", "ap"]].mean()
        assert (by_fine.hit < .5).sum() == expected.failures
        records.append(by_fine.assign(method=method).reset_index())
    result = pd.concat(records)
    result.to_csv(out / "by_subclass.csv", index=False)
    hits = result.pivot(index=["make_id", "fine"], columns="method", values="hit")
    ap = result.pivot(index=["make_id", "fine"], columns="method", values="ap")
    assert hits.notna().all().all() and ap.notna().all().all()
    for control in ["dino", "ksub", "concat"]:
        gain = per_class["joint"].ap - per_class[control].ap
        increases = (gain.unstack(0) > 0).all(1).sum()
        print(dataset, control, "coarse classes with AP gains in all seeds", increases,
              "of", len(gain.unstack(0)), "fine AP wins", (ap.joint > ap[control]).sum(),
              "recovered", ((hits.joint >= .5) & (hits[control] < .5)).sum(),
              "lost", ((hits.joint < .5) & (hits[control] >= .5)).sum())
    print(dataset, "AP tenth percentile", ap.quantile(.1).round(4).to_dict())


if __name__ == "__main__":
    for labels in ("maskcon_new", "cifar100"):
        audit(labels)
