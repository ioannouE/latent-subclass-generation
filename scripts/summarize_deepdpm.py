"""Scores DeepDPM's own assignments (scripts/run_deepdpm.py) against the hidden subclasses (evaluation only). The PCA dimension is chosen on val
ACC own (mean over seeds); test is scored for the chosen dimension only. ACC own = Hungarian ACC per class with >= 2 subclasses, macro mean;
K = clusters used on train; K err = mean |K - K_c| over all classes. CPU, seconds:
    python scripts/summarize_deepdpm.py --config configs/deepdpm_maskcon_new.yaml
Output: <reports_root>/deepdpm/{summary.md, summary.csv, per_class.csv}.
"""
import argparse
from pathlib import Path

import pandas as pd

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.eval.report import exclusion_note
from lsgen.utils import REPO_ROOT, git_hash, load_config
from summarize_ksub import own_accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, out = Path(dcfg["derived_root"]), Path(dcfg["reports_root"]) / "deepdpm"
    fine = load_labels(derived, dcfg["data_root"], cfg["labels"]).fine_id
    classes = coarse_classes(dcfg["data_root"], cfg["labels"])

    def score(dim, split):
        """Per-class table over the seeds: K on train, ACC own on `split`."""
        runs = {s: pd.read_csv(derived / "deepdpm" / f"{cfg['backbone']}{cfg['tag']}_d{dim}_s{s}.csv") for s in cfg["seeds"]}
        return pd.concat([classes.assign(dim=dim, seed=s, split=split, k=r[r.split == "train"].groupby("make_id").cluster.nunique(),
                                         acc_own=own_accuracy(r, fine, split)) for s, r in runs.items()])

    val = pd.concat([score(dim, "val") for dim in cfg["dims"]])
    best = val.groupby(["dim", "seed"]).acc_own.mean().groupby("dim").mean().idxmax()
    per = pd.concat([val, score(best, "test")]).assign(k_err=lambda d: (d.k - d.K_c).abs())
    seeds = per.groupby(["split", "dim", "seed"], sort=False)[["acc_own", "k_err", "k"]].mean()
    stats = seeds.groupby(["split", "dim"], sort=False).agg(["mean", "std"])
    table = pd.DataFrame({c: [f"{m:.3f} ± {s:.3f}" for m, s in zip(stats[c]["mean"], stats[c]["std"])] for c in ("acc_own", "k_err", "k")},
                         index=stats.index).reset_index()
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_class.csv")
    seeds.to_csv(out / "summary.csv")
    (out / "summary.md").write_text(
        f"# DeepDPM per coarse class on frozen {cfg['backbone']}: {cfg['labels']}\n\n"
        f"Summary written at git `{git_hash()}` from `{cfg['_config_path']}`; seeds {cfg['seeds']}. **Conflicting images excluded from every split:** "
        f"{exclusion_note(Path(dcfg['data_root']) / 'splits', labels=cfg['labels'])['excluded_conflicting_images']}\n\n"
        f"PCA dimension chosen on val ACC own: **{best}**; test scored for it only. K = mean clusters per class on train (true mean "
        f"{classes.K_c.mean():.2f}); K err over all classes.\n\n" + table.to_markdown(index=False) + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
