"""Label-free K estimators for ksub compared on frozen features (docs/EXPERIMENT_KSUB.md, "K estimators"). Per estimator, seed and coarse class:
K-hat on the frozen train features (estimate_k, coarse labels only), then ksub's frozen readout: k-means with K-hat on train f, every val image
to its nearest centroid (cosine). Scored against the hidden subclasses (evaluation only): K err = mean |K-hat - K_c|, under = share of classes
with K-hat < K_c, bias = mean K-hat - K_c, ACC own = Hungarian ACC of the val assignment. Test is not used. CPU:
    CONFIG=configs/kest_maskcon_new.yaml sbatch slurm/compare_k_estimators.sh
Output: <reports_root>/<report_dir>/{summary.md, summary.csv, per_class.csv} with provenance.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.data.splits import load_split
from lsgen.eval.report import exclusion_note
from lsgen.eval.representation import hungarian_acc
from lsgen.methods.repr.ksub.model import estimate_k, init_prototypes, soft_assign
from lsgen.methods.sustain import sustain_fit
from lsgen.utils import REPO_ROOT, git_hash, load_config
from train_geosub import load_features


def run(name, params, seed, f, coarse, val_f, val_coarse, val_fine, classes, k_max, class_keep=None):
    """Per-class table of one estimator and seed: K-hat on train f, and the val ACC of k-means with it on train f (own_clusters: of SUSTAIN's
    own clusters instead; same K-hat, PCA and seed, so the same partition). class_keep (low, high): imbalance control, each coarse class keeps
    a random share of its train images drawn from that range (by seed, so the same images for every estimator; coarse labels only)."""
    if class_keep:
        rng = np.random.default_rng(seed)
        keep = torch.from_numpy(rng.uniform(size=len(f)) < rng.uniform(*class_keep, len(classes))[coarse.numpy()])
        f, coarse = f[keep], coarse[keep]
    p = dict(params)
    own, k_max = p.pop("own_clusters", False), p.pop("k_max", k_max)
    k = estimate_k(f, coarse, len(classes), k_max, seed, **p)
    fit = (lambda z, _, s: sustain_fit(z, k_max, s, p.get("attention", False))) if own else None
    mu = init_prototypes(f, coarse, k.tolist(), seed, fit)
    assign = soft_assign(val_f, val_coarse, mu, k).argmax(1).numpy()
    c = val_coarse.numpy()
    acc = [hungarian_acc(val_fine[c == i], assign[c == i]) for i in range(len(classes))]
    return classes.assign(estimator=name, seed=seed, k=k.numpy(), acc_own=acc).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kest_maskcon_new.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    labels = load_labels(derived, dcfg["data_root"], cfg["labels"])
    classes = coarse_classes(dcfg["data_root"], cfg["labels"])
    ids = {s: load_split(splits_dir, s, labels=cfg["labels"]) for s in ("train", "val")}  # conflicting images dropped
    feats = {s: load_features(derived / "features" / f"{cfg['backbone']}_{cfg['crop'].split('_')[-1]}" / f"{s}.csv", ids[s]) for s in ids}
    coarse = {s: torch.from_numpy(labels.make_id.loc[ids[s]].to_numpy()) for s in ids}
    val_fine = labels.fine_id.loc[ids["val"]].to_numpy()  # evaluation only

    jobs = [delayed(run)(name, params, seed, feats["train"], coarse["train"], feats["val"], coarse["val"], val_fine, classes, cfg["k_max"],
                         cfg.get("class_keep"))
            for name, params in cfg["estimators"].items() for seed in cfg["seeds"]]
    per = pd.concat(Parallel(n_jobs=cfg["n_jobs"])(jobs)).assign(err=lambda d: (d.k - d.K_c).abs(), under=lambda d: d.k < d.K_c,
                                                                  bias=lambda d: d.k - d.K_c)
    per = per[per.K_c >= 2]
    seeds = per.groupby(["estimator", "seed"], sort=False)[["err", "under", "bias", "acc_own"]].mean()
    stats = seeds.groupby("estimator", sort=False).agg(["mean", "std"])
    table = pd.DataFrame({col: [f"{m:.3f} ± {s:.3f}" for m, s in zip(stats[col]["mean"], stats[col]["std"])]
                          for col in ("err", "under", "bias", "acc_own")}, index=stats.index)
    table.columns = ["K err", "under", "bias", "ACC own (val)"]
    wide = per.groupby(["coarse_name", "K_c", "estimator"], sort=False)[["k", "acc_own"]].mean().unstack("estimator")

    out = Path(dcfg["reports_root"]) / cfg["report_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(out / "summary.csv")
    per.to_csv(out / "per_class.csv", index=False)
    excl = exclusion_note(splits_dir, labels=cfg["labels"])
    control = f"**Imbalance control:** each coarse class keeps a random share in {cfg['class_keep']} of its train images. " if cfg.get("class_keep") else ""
    (out / "summary.md").write_text(
        f"# Label-free K estimators on frozen {cfg['backbone']} ({cfg['labels']}, K-hat on train, ACC own on val)\n\n"
        f"Provenance: git `{git_hash()}`, config `{args.config}`, seeds {cfg['seeds']}, k_max {cfg['k_max']} unless set per estimator. {control}"
        f"**Conflicting images excluded from every split:** {excl['excluded_conflicting_images']} ({excl['note']}).\n\n"
        "Mean ± std over seeds of means over classes with K_c >= 2. K err = mean |K-hat - K_c|; under = share of classes with K-hat < K_c; "
        "bias = mean K-hat - K_c; ACC own = Hungarian ACC of the val images' nearest k-means centroid (k-means with K-hat on train f), as ksub's "
        "frozen readout (own_clusters: the estimator's own clusters instead of k-means). Fine labels are used for scoring only.\n\n"
        f"Estimators: {json.dumps(cfg['estimators'])}\n\n{table.to_markdown()}\n\n"
        f"## Per class (mean over seeds): K-hat and ACC own\n\n{wide.round(3).to_markdown()}\n")
    print(table.to_markdown())


if __name__ == "__main__":
    main()
