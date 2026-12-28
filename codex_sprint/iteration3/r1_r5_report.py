"""R1-R5 of DINOv3-L, ksub, BuCSFR and Conditional (pooled) on test, mean over seeds 0-2: test_results/R1_R5.{md,csv}.
DINOv3-L, ksub and Conditional come from the same evaluator. BuCSFR has the metrics of benchmarking_sota/R1_R5_seeds.csv only."""
from pathlib import Path

import pandas as pd

from lsgen.eval.report import macro_row
from lsgen.utils import load_config

ROOT = Path(__file__).resolve().parent
DATASETS = {"maskcon_new": "Cars", "cifar100": "CIFAR-100", "breeds_living17": "Living-17", "breeds_entity30": "Entity-30"}
PERCENT = {"knn_make": "R1 20-NN", "probe_make": "R1 probe", "recall1": "R2 R@1", "probe_fine": "R2 fine probe", "acc_oracle": "R2 ACC, true K",
           "acc_khat": "R2 ACC, silhouette K"}
RATIO = {"nmi_oracle": "R2 NMI, true K", "d0/d1": "R3 D0/D1", "d1/d2": "R3 D1/D2", "var_ratio": "R4 var.", "pr_subclass": "R4 rank",
         "ari_seeds": "R5 init", "ari_boot": "R5 boot"}
SOTA = {"coarse": "knn_make", "d01": "d0/d1", "d12": "d1/d2"}  # names that differ in R1_R5_seeds.csv


def rows():
    sota = pd.read_csv(ROOT.parent / "benchmarking_sota/R1_R5_seeds.csv").rename(columns=SOTA)
    for labels, name in DATASETS.items():
        cfg = load_config(f"configs/eval_repr_ksub_{labels}_pool_test.yaml")
        folder = Path(load_config(cfg["data_config"])["reports_root"]) / cfg["report_dir"]
        dino, *ksub = [folder / f'{e}_{cfg["crop_sizes"][0]}' for e in cfg["encoders"]]
        cond = [ROOT / "test_results" / labels / f"s{s}" / "r1_r5" for s in range(3)]
        for method, runs in (("DINOv3-L", [dino]), ("ksub", ksub), ("Conditional", cond)):
            for seed, run in enumerate(runs):
                yield {"dataset": name, "method": method, "seed": seed, **macro_row(run)}
        yield from sota[(sota.dataset == name) & (sota.method == "BuCSFR")].to_dict("records")


def main():
    cols = {**PERCENT, **RATIO}
    seeds = pd.DataFrame(rows())[["dataset", "method", "seed", *cols]]
    assert (seeds[seeds.method != "DINOv3-L"].groupby(["dataset", "method"]).size() == 3).all()
    seeds.to_csv(ROOT / "test_results/R1_R5.csv", index=False)
    seeds[list(PERCENT)] *= 100
    mean = seeds.groupby(["dataset", "method"])[list(cols)].mean()
    std = seeds.groupby(["dataset", "method"])[list(cols)].std()
    order = ["DINOv3-L", "ksub", "BuCSFR", "Conditional"]
    text = ["# R1-R5 on test", "", (__doc__ or "").strip(), "", "Conflicting images are excluded. The test sets had been inspected before, so this is exploratory.",
            "Mean ± std over seeds; DINOv3-L is one deterministic run. A dash: not computed. BuCSFR is a head on frozen DINOv3-L."]
    fmt = lambda v, s, c: "–" if pd.isna(v) else f"{v:.{2 if c in PERCENT else 3}f}" + ("" if pd.isna(s) else f" ± {s:.{2 if c in PERCENT else 3}f}")  # noqa: E731
    for name in [*DATASETS.values(), "Mean of the four"]:
        m, s = (mean.groupby("method").mean(), None) if name not in DATASETS.values() else (mean.loc[name], std.loc[name])
        text += ["", f"## {name}", "", "| Metric | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
        text += [f"| {label} | " + " | ".join(fmt(m.at[o, c], float("nan") if s is None else s.at[o, c], c) for o in order) + " |"
                 for c, label in cols.items()]
    (ROOT / "test_results/R1_R5.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
