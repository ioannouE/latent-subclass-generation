"""Paired CPU validation heads and their equal-weight DINO concatenations."""
import json
import pandas as pd
from common import settings, ROOT
from lsgen.utils import load_config

if __name__ == "__main__":
    params = load_config(ROOT / "configs/short.yaml")
    data = []
    for task in [0, 1]:
        _, _, _, recipe, _, out = settings(task)
        for arm in params["arms"]:
            run = json.loads((out / f"short_{arm}.json").read_text())
            assert run["seed"] == 0 and run["split"] == "val" and len(run["losses"]) == params["epochs"]
            frame = pd.read_csv(out / f"short_{arm}" / "scores.csv")
            assert set(frame.method) == {"head", "concat"}
            data.append(frame.assign(dataset=recipe["labels"]))
    all_runs = pd.concat(data, ignore_index=True)
    assert all_runs.groupby(["dataset", "make_id"]).k.nunique().eq(1).all()
    summary = all_runs.groupby(["dataset", "method", "arm"])[
        ["acc", "ap", "coverage", "coarse", "recall1", "ari", "d01", "d12", "pr_subclass"]].mean()
    folder = ROOT / "results/summary_short"
    folder.mkdir(exist_ok=True)
    summary.to_csv(folder / "summary.csv")
    all_runs.to_csv(folder / "classes.csv", index=False)
    (folder / "REPORT.md").write_text(
        "# Exploratory CPU validation\n\nSeed 0. Twenty epochs. Train only, evaluated on val. "
        "All arms use identical Ward readout counts. The consensus loss mixes prototype and tree agreement "
        "with equal weights. These runs are separate from the official 100-epoch experiment.\n\n"
        + summary.reset_index().to_markdown(index=False, floatfmt=".4f") + "\n")
    print(summary.round(4).to_string())
