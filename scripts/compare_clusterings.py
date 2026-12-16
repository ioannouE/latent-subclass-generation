"""Soft mixture vs k-means on frozen features with the true K (docs/EXPERIMENT_SOFT.md, M2). Per coarse class and seed, every arm is fitted on the
train features and labels each val image; scored by ACC own = Hungarian ACC against the hidden subclasses. x = f on the class's top train PCs,
re-normalised to unit length. Test is not used.
  kmeans (ksub's clustering, on f), kmeans_pca (on x)         references
  movmf (from kmeans_pca), movmf_bg (+ uniform background), movmf_anneal      the soft mixture (lsgen/eval/clustering.py)
  centroid_true, kmeans_true, movmf_true                      DIAGNOSTIC: start from the true train subclass means (fine labels), never a method
CPU: CONFIG=configs/soft_maskcon_new.yaml sbatch slurm/compare_clusterings.sh
Output: <reports_root>/<report_dir>/{summary.md, summary.csv, per_class.csv, bootstrap.csv}.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.data.splits import load_split
from lsgen.eval.clustering import anneal_mixture, fit_mixture, mixture_e_step
from lsgen.eval.report import exclusion_note
from lsgen.eval.representation import error_shares, hungarian_acc, l2norm
from lsgen.eval.stats import bootstrap
from lsgen.utils import REPO_ROOT, git_hash, load_config
from train_geosub import load_features

REFERENCES, MIXTURES = ["kmeans", "kmeans_pca"], ["movmf", "movmf_bg", "movmf_anneal"]
COLUMNS = {"acc_own": "ACC own", "no_cluster": "wrong: no cluster", "surplus": "wrong: surplus cluster", "other": "wrong: other's cluster",
           "in_use": "clusters in use / K", "objective": "objective (train)", "entropy": "entropy / log K", "kappa": "kappa", "background": "background share"}


def fit_class(f, f_val, fine, k, seed, n_pcs):
    """{arm: (cluster of every val image, {train statistics})} for one coarse class. fine: hidden subclass (0..k-1) of the train images, for the
    diagnostic arms only. objective: k-means inertia (lower is better) or the mixture's mean log-likelihood (higher is better)."""
    pca = PCA(min(n_pcs, len(f) - 1), random_state=seed).fit(f)
    x, x_val = (l2norm(pca.transform(v).astype(float)) for v in (f, f_val))
    true = np.eye(k)[fine]
    out = {}

    def add_centres(arm, train, val, centres, inertia=np.nan):  # nearest centre by cosine, as ksub
        near = [(v @ l2norm(centres).T).argmax(1) for v in (train, val)]
        out[arm] = near[1], {"objective": inertia, "in_use": len(np.unique(near[0])) / k}
        return near[0]

    def add_mixture(arm, p):
        (r, ll), r_val = mixture_e_step(x, p), mixture_e_step(x_val, p)[0]
        q = r[:, :k] / r[:, :k].sum(1, keepdims=True)
        out[arm] = r_val[:, :k].argmax(1), {
            "objective": ll, "in_use": len(np.unique(q.argmax(1))) / k, "kappa": p["kappa"],
            "entropy": -(q * np.log(np.maximum(q, 1e-12))).sum(1).mean() / np.log(k), "background": r[:, k:].sum() / len(x)}

    km = KMeans(k, n_init=10, random_state=seed).fit(f)
    add_centres("kmeans", f, f_val, km.cluster_centers_, km.inertia_)
    km = KMeans(k, n_init=10, random_state=seed).fit(x)
    start = np.eye(k)[add_centres("kmeans_pca", x, x_val, km.cluster_centers_, km.inertia_)]
    movmf = fit_mixture(x, start, k)
    add_mixture("movmf", movmf)
    add_mixture("movmf_bg", fit_mixture(x, np.column_stack([0.95 * start, np.full(len(x), 0.05)]), k))
    add_mixture("movmf_anneal", anneal_mixture(x, k, movmf["kappa"], seed))
    means = true.T @ x / true.sum(0)[:, None]
    add_centres("centroid_true", x, x_val, means)
    km = KMeans(k, init=means, n_init=1).fit(x)
    add_centres("kmeans_true", x, x_val, km.cluster_centers_, km.inertia_)
    add_mixture("movmf_true", fit_mixture(x, true, k))
    return out


def paired_differences(assign, fine, seeds):
    """metric(idx) for stats.bootstrap: ACC own of every mixture minus each reference on the same val images, seeds averaged."""
    def metric(idx):
        acc = {a: np.mean([hungarian_acc(fine[idx], assign[a, s][idx]) for s in seeds]) for a in REFERENCES + MIXTURES}
        return {f"{a} - {b}": acc[a] - acc[b] for b in REFERENCES for a in MIXTURES}
    return metric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/soft_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    labels = load_labels(derived, dcfg["data_root"], cfg["labels"])
    classes = coarse_classes(dcfg["data_root"], cfg["labels"])
    ids = {s: load_split(splits_dir, s, labels=cfg["labels"]) for s in ("train", "val")}  # conflicting images dropped
    folder = derived / "features" / f"{cfg['backbone']}_{cfg['crop'].split('_')[-1]}"
    feats = {s: load_features(folder / f"{s}.csv", ids[s]).numpy() for s in ids}
    coarse = {s: labels.make_id.loc[ids[s]].to_numpy() for s in ids}
    fine = {s: labels.fine_id.loc[ids[s]].to_numpy() for s in ids}
    rows_of = {s: {c: np.flatnonzero(coarse[s] == c) for c in classes.index} for s in ids}
    scored = [c for c in classes.index if len(np.unique(fine["val"][rows_of["val"][c]])) >= 2]  # as ksub's ACC own

    jobs = [(c, s) for c in scored for s in cfg["seeds"]]
    subclass = {c: np.unique(fine["train"][rows_of["train"][c]], return_inverse=True)[1] for c in scored}
    assert all(subclass[c].max() + 1 == classes.K_c[c] for c in scored), "a subclass has no train image"
    fits = Parallel(cfg["n_jobs"])(delayed(fit_class)(feats["train"][rows_of["train"][c]], feats["val"][rows_of["val"][c]], subclass[c],
                                                      int(classes.K_c[c]), s, cfg["n_pcs"]) for c, s in jobs)
    assign, rows = {}, []
    for (c, seed), arms in zip(jobs, fits):
        va = rows_of["val"][c]
        for arm, (cluster, stats) in arms.items():
            assign.setdefault((arm, seed), np.full(len(ids["val"]), -1))[va] = cluster
            rows.append({"arm": arm, "seed": seed, "make_id": c, "acc_own": hungarian_acc(fine["val"][va], cluster),
                         **error_shares(fine["val"][va], cluster), **stats})
    per = pd.DataFrame(rows).join(classes, on="make_id")
    boot = bootstrap(paired_differences(assign, fine["val"], cfg["seeds"]), {c: rows_of["val"][c] for c in scored}, cfg["n_boot"],
                     n_jobs=cfg["n_jobs"])

    runs = per.groupby(["arm", "seed"], sort=False)[list(COLUMNS)].mean()
    stats = runs.groupby("arm", sort=False).agg(["mean", "std"])
    table = stats.xs("mean", axis=1, level=1).round(3).astype(object)
    table["acc_own"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(stats["acc_own"]["mean"], stats["acc_own"]["std"])]
    macro = boot[boot.group == "macro"].set_index("metric")[["mean", "lo", "hi"]].round(3)
    wide = per.groupby(["coarse_name", "K_c", "arm"], sort=False).acc_own.mean().unstack("arm")

    out = Path(dcfg["reports_root"]) / cfg["report_dir"]
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "summary.csv")
    per.to_csv(out / "per_class.csv", index=False)
    boot.to_csv(out / "bootstrap.csv", index=False)
    excl = exclusion_note(splits_dir, labels=cfg["labels"])
    (out / "summary.md").write_text(
        f"# Soft mixture vs k-means on frozen {cfg['backbone']} ({cfg['labels']}, fitted on train, scored on val)\n\n"
        f"**Uses K** (the true K_c). `*_true` arms start from the true train subclass means: diagnostic, not methods.\n"
        f"Provenance: git `{git_hash()}`, config `{cfg['_config_path']}`, seeds {cfg['seeds']}, top {cfg['n_pcs']} PCs per class. "
        f"**Conflicting images excluded from every split:** {excl['excluded_conflicting_images']} ({excl['note']}).\n\n"
        "Macro means over coarse classes, averaged over seeds (ACC own: ± std over seeds). The three `wrong` columns are shares of all val images and "
        "add up to 1 - ACC own. objective: k-means inertia (lower is better; `kmeans` is on f, not comparable) or mixture log-likelihood per image "
        "(higher is better; compare `movmf*` without background only). entropy / log K: 0 = hard, 1 = uniform; without the background.\n\n"
        f"{table.rename(columns=COLUMNS).to_markdown()}\n\n"
        f"## Paired difference in ACC own ({cfg['n_boot']} bootstrap resamples of the val images within coarse class, seeds averaged; 95% CI)\n\n"
        f"{macro.to_markdown()}\n\n## ACC own per class (mean over seeds)\n\n{wide.round(3).to_markdown()}\n")
    print(table.to_string(), macro.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
