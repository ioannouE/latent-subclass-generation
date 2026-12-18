"""Representation metrics R1-R5 (docs/METRICS.md) for cached embeddings. CPU, hours at n_boot=1000:
    sbatch slurm/eval_representation.sh
scripts/rescore_repr.py recomputes tables of existing results with the config each one recorded.
Output: <reports_root>/<report_dir>/<encoder>_<crop>/*.csv (default repr/; `labels` picks the label scheme, configs/labels.yaml) + summary.json. Fit/reference = train, scored on test
(or on val with `split: val`, for choices made on val).
Only the tables listed in the config under `tables` are (re)computed; the others are left as they are.
R2 / R5 cluster with k-means unless the config has a `clustering` entry (Leiden or diffusion maps, lsgen/eval/clustering.py).
Table `literature`: whole-split Recall@K (MaskCon) and global clustering accuracy / ARI (FALCON), docs/METRICS.md.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.eval.clustering import fitter
from lsgen.eval.report import write_results
from lsgen.eval.representation import (ari_metric, cluster, cluster_space, distance_matrix, hungarian_correct, khat_error, kmeans_fit,
                                       knn_correct, l2norm, probe_correct, r2_metric, r3_metric, r4_metric, r5_make, recall1_correct,
                                       recall_hits, union_clusters)
from lsgen.eval.stats import bootstrap, bootstrap_table
from lsgen.features.extract import read_csv
from lsgen.utils import REPO_ROOT, load_config, setup_logging

log = logging.getLogger("eval_representation")
KHAT_DRAWS = 200  # subsample draws for the CIs of r2_khat (each draw reruns the K-hat search); 1000 until 18 Dec 2026


def load(derived, enc, split, meta, keep):
    """Embeddings and labels of the images in keep (the split under the label scheme; cached features may hold more, never fewer)."""
    files, x = read_csv(derived / "features" / enc / f"{split}.csv")
    ids = np.array([f[:-4] for f in files])
    m = np.isin(ids, keep)
    if m.sum() != len(keep):
        raise ValueError(f"{enc} {split}: {len(keep) - m.sum()} images of the split have no embedding")
    return x[m], meta.loc[ids[m]]


def r5_tables(z, groups, k_of_make, fit):
    """R5 per make: mean ARI between seeds / bootstrap fits (K_c >= 2) and K-hat error (K_c = 1). The macro CI of the
    ARI columns is the 2.5/97.5 percentile of the make-averaged ARI of the i-th bootstrap fit."""
    rows, runs = [], []
    for c, idx in groups.items():
        if k_of_make[c] >= 2:
            r = r5_make(z[idx], k_of_make[c], fit=fit)
            rows.append({"make_id": c, "ari_seeds": np.mean(r["ari_seeds"]), "ari_boot": np.mean(r["ari_boot"])})
            runs.append(r["ari_boot"])
        else:
            rows.append({"make_id": c, "khat_error": khat_error(z[idx], fit=fit)})
    t = pd.DataFrame(rows)
    macro = {"make_id": "macro", **t.drop(columns="make_id").mean().to_dict()}
    lo, hi = np.percentile(np.mean(runs, 0), [2.5, 97.5])
    return pd.concat([t, pd.DataFrame([macro | {"ari_boot_lo": lo, "ari_boot_hi": hi}])], ignore_index=True)


def r4_table(metric, groups, nb, seed, nj, subsample):
    """var_ratio gets subsample CIs. pr_subclass (effective rank) grows with the number of points, so resampling with
    duplicates and subsampling both bias it: it is reported as a point estimate (lo / hi are NaN)."""
    t = bootstrap(metric, groups, nb, seed, nj, subsample)
    t.loc[t.metric == "pr_subclass", ["lo", "hi"]] = np.nan
    return t


def repr_tables(xtr, mtr, xte, mte, cfg):
    make, fine = mte.make_id.to_numpy(), mte.fine_id.to_numpy()
    groups = {c: np.flatnonzero(make == c) for c in np.unique(make)}
    k_of_make = {c: len(np.unique(fine[i])) for c, i in groups.items()}
    multi = {c: i for c, i in groups.items() if k_of_make[c] >= 2}
    nb, nj, seed = cfg["n_boot"], cfg["n_jobs"], cfg["seed"]
    log.info("%d makes, %d with K_c >= 2, %d with K_c = 1", len(groups), len(multi), len(groups) - len(multi))

    def r1():
        t = pd.DataFrame({"make_id": make, "knn_make": knn_correct(xtr, mtr.make_id, xte, make, cfg["knn_k"]),
                          "probe_make": probe_correct(xtr, mtr.make_id, xte, make)})
        return bootstrap_table(t, "make_id", ["knn_make", "probe_make"], nb, seed, nj)

    def r2_within_make():
        recall1, probe_fine = np.full(len(make), np.nan), np.full(len(make), np.nan)
        for c, idx in multi.items():
            tr = (mtr.make_id == c).to_numpy()
            recall1[idx] = recall1_correct(xte[idx], fine[idx])
            probe_fine[idx] = probe_correct(xtr[tr], mtr.fine_id[tr], xte[idx], fine[idx])
        t = pd.DataFrame({"make_id": make, "recall1": recall1, "probe_fine": probe_fine})[np.isfinite(recall1)]
        return bootstrap_table(t, "make_id", ["recall1", "probe_fine"], nb, seed, nj)

    z = cluster_space(xte, make, cfg.get("cluster_pcs", 50), seed)  # cluster_pcs: null clusters the full embedding
    fit = fitter(**cfg["clustering"]) if "clustering" in cfg else kmeans_fit

    def literature():
        """Both clusterings use K. "global": k-means with the total number of subclasses on all embeddings, no coarse label (FALCON's
        protocol for an embedding); "global_coarse": R2's per-make oracle-K clusterings together. Neighbours, clusterings and the matching of
        clusters to subclasses are those of the whole split; the CIs resample the images. ARI: subsamples, as duplicated images inflate it."""
        clusterings = {"global": cluster(l2norm(xte), len(np.unique(fine)), seed), "global_coarse": union_clusters(z, groups, k_of_make, seed, fit)}
        t = pd.DataFrame({f"recall@{k}": h for k, h in recall_hits(xte, fine).items()} | {f"acc_{n}": hungarian_correct(fine, c) for n, c in clusterings.items()})
        return pd.concat([bootstrap_table(t.assign(group="all"), "group", list(t.columns), nb, seed, nj),
                          bootstrap(ari_metric(fine, clusterings), {"all": np.arange(len(fine))}, nb, seed, nj, cfg["subsample"])], ignore_index=True)

    tables = {  # lazy: cfg["tables"] chooses what is computed
        "r1": r1, "r2_within_make": r2_within_make,
        "r2_oracle": lambda: bootstrap(r2_metric(z, make, fine, k_of_make, seed, fit=fit), multi, nb, seed, nj),
        "r2_khat": lambda: bootstrap(r2_metric(z, make, fine, k_of_make, seed, True, fit), multi, min(nb, KHAT_DRAWS), seed, nj, cfg["subsample"]),
        "r3": lambda: bootstrap(r3_metric(distance_matrix(xte), make, fine), groups, nb, seed, nj),
        "r4": lambda: r4_table(r4_metric(l2norm(xte), fine), multi, nb, seed, nj, cfg["subsample"]),
        "r5": lambda: r5_tables(z, groups, k_of_make, fit), "literature": literature}
    return {name: tables[name]() for name in cfg["tables"]}


def score(cfg, name, out_dir):
    """Compute the tables cfg["tables"] for the cached embeddings `name` (<encoder>_<crop>) and write them to out_dir."""
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    labels, split = cfg.get("labels", "make"), cfg.get("split", "test")
    meta = load_labels(derived, dcfg["data_root"], labels)[["make_id", "fine_id"]]
    (xtr, mtr), (xte, mte) = (load(derived, name, s, meta, load_split(splits_dir, s, labels=labels)) for s in ("train", split))
    log.info("%s: train %d, %s %d", name, len(xtr), split, len(xte))
    write_results(out_dir, repr_tables(xtr, mtr, xte, mte, cfg), cfg, cfg["seed"], dataset_hash, splits_dir, encoder=name, split=split,
                  n_train=len(xtr), n_test=len(xte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval_representation.yaml")
    cfg = load_config(ap.parse_args().config)
    reports = Path(load_config(REPO_ROOT / cfg["data_config"])["reports_root"]) / cfg.get("report_dir", "repr")
    setup_logging()
    for enc in cfg["encoders"]:
        for size in cfg["crop_sizes"]:
            score(cfg, f"{enc}_{size}", reports / f"{enc}_{size}")


if __name__ == "__main__":
    main()
