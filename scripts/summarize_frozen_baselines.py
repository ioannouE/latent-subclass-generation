"""Summary of FALCON / GEORGE on frozen features (scripts/train_frozen_baselines.py, then R1-R5 by scripts/eval_representation.py with
configs/eval_repr_frozen_baselines_*.yaml), in the columns of scripts/summarize_ksub.py, mean ± std over seeds. ACC own = Hungarian ACC of the
method's own assignment per class with >= 2 subclasses, macro mean: FALCON's fine-classifier argmax on test; GEORGE's clusters, on train
(GEORGE clusters only the train images). K = distinct assignments per class on train; K err = mean |K - K_c| over classes. CPU, seconds:
    python scripts/summarize_frozen_baselines.py --config configs/frozen_baselines_cifar100.yaml
Output: <reports_root>/frozen_baselines/{summary.md, summary.csv}.
"""
import argparse
from pathlib import Path

import pandas as pd

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.eval.report import exclusion_note, macro_row
from lsgen.utils import REPO_ROOT, git_hash, load_config
from summarize_ksub import COLUMNS, own_accuracy

RUNS = {"falcon": ("ksub_clusters", "test"), "george_erm": (None, None), "george": ("george_clusters", "train")}  # where the own assignment is


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, reports = Path(dcfg["derived_root"]), Path(dcfg["reports_root"]) / "frozen_baselines"
    size, tag = cfg["crop"].split("_")[-1], cfg.get("tag", "")
    fine = load_labels(derived, dcfg["data_root"], cfg["labels"]).fine_id
    k_c = coarse_classes(dcfg["data_root"], cfg["labels"]).K_c
    rows = []
    for method, (folder, split) in RUNS.items():
        for seed in cfg["seeds"]:
            run = f"{method}_frozen{tag}_s{seed}"
            row = {"method": method, "seed": seed, **macro_row(reports / f"{run}_{size}")}
            if folder:
                clusters = pd.read_csv(derived / folder / f"{run}.csv")
                clusters = clusters if "split" in clusters else clusters.assign(split="train")
                k = clusters[clusters.split == "train"].groupby("make_id").cluster.nunique().reindex(k_c.index, fill_value=0)
                row |= {"acc_own": own_accuracy(clusters, fine, split).mean(), "k_err": (k - k_c).abs().mean()}
            rows.append(row)
    runs = pd.DataFrame(rows)
    runs.to_csv(reports / "summary.csv", index=False)
    cols = [k for k in COLUMNS if k in runs]
    stats = runs.groupby("method", sort=False)[cols].agg(["mean", "std"])
    table = pd.DataFrame({COLUMNS[k]: [f"{stats.at[m, (k, 'mean')]:.3f} ± {stats.at[m, (k, 'std')]:.3f}" for m in stats.index] for k in cols},
                         index=stats.index).rename_axis("run")
    (reports / "summary.md").write_text(
        f"# FALCON / GEORGE on frozen {cfg['backbone']} (ksub's protocol): {cfg['labels']}, test\n\n"
        f"Summary written at git `{git_hash()}` from `{cfg['_config_path']}`; seeds {cfg['seeds']}. **Conflicting images excluded from every split:** "
        f"{exclusion_note(Path(dcfg['data_root']) / 'splits', labels=cfg['labels'])['excluded_conflicting_images']}\n\n"
        "Columns as scripts/summarize_ksub.py. ACC own: FALCON = its fine-classifier argmax on test (uses K); GEORGE = its own clusters on train "
        "(its own K, silhouette); george_erm has none. K err over all classes.\n\n" + table.to_markdown() + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
