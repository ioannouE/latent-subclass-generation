"""Second-encoder gate (docs/EXPERIMENT_SECOND_ENCODER.md): does a second frozen encoder hold subclass information the reference encoder lacks?
Per dataset, coarse class and seed, with the true K, fitted on train and scored on val, in each encoder's space and in `concat` (all encoders,
each scaled to the same spread within the class):
  acc    k-means (10 inits), val images to the nearest centre by cosine (ksub's frozen readout), scored as ACC own
  true   DIAGNOSTIC: val images to the nearest true train subclass mean
  group  DIAGNOSTIC: the subclasses that the reference's k-means merges on train; their val images to the nearest true mean within the group
Fine labels score the arms and build the two diagnostics; nothing here is a method. Test is not used. CPU:
    sbatch slurm/encoder_gate.sh
Output per dataset: <reports_root>/<report_dir>/{summary.md, bootstrap.csv (per coarse class and macro, 95% CIs)}.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.data.splits import load_split
from lsgen.eval.clustering import equal_spread, merged_groups
from lsgen.eval.report import exclusion_note
from lsgen.eval.representation import l2norm
from lsgen.eval.stats import bootstrap
from lsgen.eval.synthesis import matched_correct
from lsgen.utils import REPO_ROOT, git_hash, load_config
from train_geosub import load_features

KINDS = {"group": "pairs", "acc": "clusters", "true": "information"}  # flag -> the rule it decides (spec)


def nearest(x, centres):
    return (x @ l2norm(centres).T).argmax(1)


def fit_class(train, val, sub, sub_val, k, seed):
    """One coarse class. train, val: {encoder: (n, d) L2-normalised features}, the reference encoder first; sub, sub_val: subclass 0..k-1 of every
    image (scoring and diagnostics only). Returns {space: {cluster: k-means cluster of every val image, true / group: is the val image nearest to
    its own subclass mean, among all subclasses / among those of its merged group (NaN outside a group)}} and the number of merged subclasses."""
    spaces = {e: (train[e], val[e]) for e in train} | {"concat": equal_spread(list(train.values()), list(val.values()))}
    onehot, groups, out = np.eye(k)[sub], None, {}
    for name, (x, xv) in spaces.items():
        centres = KMeans(k, n_init=10, random_state=seed).fit(x).cluster_centers_
        if groups is None:
            groups = merged_groups(sub, nearest(x, centres))
        sim = xv @ l2norm(onehot.T @ x / onehot.sum(0)[:, None]).T
        rival = groups[None, :] == groups[sub_val][:, None]  # (n_val, k): the subclasses of the image's own group
        out[name] = {"cluster": nearest(xv, centres), "true": sim.argmax(1) == sub_val,
                     "group": np.where(groups[sub_val] >= 0, np.where(rival, sim, -np.inf).argmax(1) == sub_val, np.nan)}
    return out, int((groups >= 0).sum())


def gate_metric(flags, ref, others):
    """metric(idx) for stats.bootstrap. flags: {"<kind>_<space>": (seeds, n_val) 1 / 0 / NaN}. Every flag's mean over the val images idx (per seed,
    then over seeds), each other space minus the reference, and the share of the reference's wrong images that another encoder's clusters get right."""
    def metric(idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a class without merged subclasses: NaN, ignored in the macro mean
            m = {n: np.nanmean(np.nanmean(f[:, idx], 1)) for n, f in flags.items()}
            m |= {f"{kind}_{sp} - {ref}": m[f"{kind}_{sp}"] - m[f"{kind}_{ref}"] for kind in KINDS for sp in others + ["concat"]}
            wrong = flags[f"acc_{ref}"][:, idx] == 0
            m |= {f"{e} right where {ref} wrong": np.nanmean([f[idx][w].mean() for f, w in zip(flags[f"acc_{e}"], wrong)]) for e in others}
        return m
    return metric


def score_dataset(cfg, ds):
    dcfg = load_config(REPO_ROOT / ds["data_config"])
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    labels = load_labels(derived, dcfg["data_root"], ds["labels"])
    classes = coarse_classes(dcfg["data_root"], ds["labels"])
    ids = {s: load_split(splits_dir, s, labels=ds["labels"]) for s in ("train", "val")}  # conflicting images dropped
    feats = {e: {s: load_features(derived / "features" / f"{e}_{ds['crop_size']}" / f"{s}.csv", ids[s]).numpy() for s in ids}
             for e in cfg["encoders"]}
    coarse = {s: labels.make_id.loc[ids[s]].to_numpy() for s in ids}
    fine = {s: labels.fine_id.loc[ids[s]].to_numpy() for s in ids}
    rows = {s: {c: np.flatnonzero(coarse[s] == c) for c in classes.index} for s in ids}
    scored = [c for c in classes.index if len(np.unique(fine["val"][rows["val"][c]])) >= 2]  # as ksub's ACC own
    names = {c: np.unique(fine["train"][rows["train"][c]]) for c in scored}
    sub = {s: {c: np.searchsorted(names[c], fine[s][rows[s][c]]) for c in scored} for s in ids}
    assert all(len(names[c]) == classes.K_c[c] and (names[c][sub["val"][c]] == fine["val"][rows["val"][c]]).all() for c in scored), \
        "a subclass has no train image"

    jobs = [(c, seed) for c in scored for seed in cfg["seeds"]]
    fits = Parallel(cfg["n_jobs"])(delayed(fit_class)(*({e: feats[e][s][rows[s][c]] for e in cfg["encoders"]} for s in ids),
                                                      sub["train"][c], sub["val"][c], len(names[c]), seed) for c, seed in jobs)
    spaces = cfg["encoders"] + ["concat"]
    flags = {f"{kind}_{sp}": np.full((len(cfg["seeds"]), len(ids["val"])), np.nan) for kind in KINDS for sp in spaces}
    cluster = {sp: np.zeros_like(flags["acc_concat"], dtype=int) for sp in spaces}
    merged = np.zeros(len(cfg["seeds"]))
    for (c, seed), (arms, n_merged) in zip(jobs, fits):
        i, va = cfg["seeds"].index(seed), rows["val"][c]
        merged[i] += n_merged
        for sp in spaces:
            cluster[sp][i, va] = arms[sp]["cluster"] + 1000 * c  # cluster ids unique over coarse classes (K_c < 1000)
            flags[f"true_{sp}"][i, va], flags[f"group_{sp}"][i, va] = arms[sp]["true"], arms[sp]["group"]
    v = np.concatenate([rows["val"][c] for c in scored])
    fine_idx = np.unique(fine["val"][v], return_inverse=True)[1]
    make_of_fine = pd.Series(coarse["val"][v]).groupby(fine_idx).first().to_numpy()
    for sp in spaces:  # ACC own: clusters matched one-to-one to the subclasses of their coarse class, once, on all val images
        for i in range(len(cfg["seeds"])):
            flags[f"acc_{sp}"][i, v] = matched_correct(fine_idx, cluster[sp][i, v], make_of_fine, {g: g // 1000 for g in np.unique(cluster[sp][i, v])})

    ref, others = cfg["encoders"][0], cfg["encoders"][1:]
    boot = bootstrap(gate_metric(flags, ref, others), {c: rows["val"][c] for c in scored}, cfg["n_boot"], n_jobs=cfg["n_jobs"])
    macro = boot[boot.group == "macro"].set_index("metric")[["mean", "lo", "hi"]]
    verdict = {rule: "passes" if macro.lo[f"{kind}_concat - {ref}"] > 0 else "below the reference" if macro.hi[f"{kind}_concat - {ref}"] < 0
               else "fails" for kind, rule in KINDS.items()}
    per_class = boot[(boot.group != "macro") & boot.metric.isin([f"{k}_{sp}" for k in ("acc", "true") for sp in spaces])]
    wide = per_class.astype({"group": int}).pivot(index="group", columns="metric", values="mean").join(classes[["coarse_name", "K_c"]])
    wide = wide.set_index(["coarse_name", "K_c"])

    out = Path(dcfg["reports_root"]) / ds["report_dir"]
    out.mkdir(parents=True, exist_ok=True)
    boot.to_csv(out / "bootstrap.csv", index=False)
    excl = exclusion_note(splits_dir, labels=ds["labels"])
    (out / "summary.md").write_text(
        f"# Second-encoder gate: {' + '.join(cfg['encoders'])} ({ds['labels']}, fitted on train, scored on val)\n\n"
        f"**Uses K** (the true K_c). `true_*` and `group_*` read fine labels on train: diagnostics, not methods. Reference encoder: `{ref}`.\n"
        f"Provenance: git `{git_hash()}`, config `{cfg['_config_path']}`, seeds {cfg['seeds']}. "
        f"**Conflicting images excluded from every split:** {excl['excluded_conflicting_images']} ({excl['note']}).\n\n"
        f"Rules (docs/EXPERIMENT_SECOND_ENCODER.md; `concat` minus `{ref}`, 95% CI above 0): "
        + "; ".join(f"**{rule}** (`{kind}`) {verdict[rule]}" for kind, rule in KINDS.items()) + ".\n"
        f"Merged subclasses under `{ref}` k-means on train: {merged.mean():.1f} of {sum(len(names[c]) for c in scored)} (mean over seeds), "
        f"with {(~np.isnan(flags[f'group_{ref}'])).sum(1).mean():.0f} of {len(v)} val images.\n\n"
        f"## Macro over coarse classes, seeds averaged ({cfg['n_boot']} resamples of the val images within coarse class; 95% CI)\n\n"
        f"{macro.round(3).to_markdown()}\n\n## Per coarse class (mean over seeds)\n\n{wide.round(3).to_markdown()}\n")
    print(ds["labels"], verdict, macro.round(3).to_string(), sep="\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/encoder_gate.yaml")
    cfg = load_config(ap.parse_args().config)
    for ds in cfg["datasets"]:
        score_dataset(cfg, ds)


if __name__ == "__main__":
    main()
