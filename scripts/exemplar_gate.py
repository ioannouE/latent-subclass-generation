"""Milestone 0 of the exemplar experiment (docs/EXPERIMENT_EXEMPLAR.md): does chaining similarity through neighbours find an image's hidden
subclass better than plain DINO cosine? Val images query the train images of their coarse class; fine labels only score. Test is not used. CPU:
    sbatch slurm/exemplar_gate.sh
Output per dataset: <reports_root>/<report_dir>/{retrieval.csv (per coarse class and macro, 95% CIs), summary.json (verdict)}.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from eval_representation import load
from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.eval.report import write_results
from lsgen.eval.representation import l2norm
from lsgen.eval.retrieval import retrieval_scores
from lsgen.eval.stats import bootstrap_table
from lsgen.methods.exemplar import chained, plateau_steps, self_tuned, walk_support
from lsgen.utils import REPO_ROOT, load_config, setup_logging

log = logging.getLogger("exemplar_gate")


def query_table(q, x, rel, cfg, rng):
    """One coarse class: per query, every retrieval score of every similarity, and its AP gain over cosine."""
    cos = q @ x.T
    sims = {"random": rng.random(cos.shape), "cosine": cos, "selftuned": self_tuned(q, x, cfg["n_neighbors"])}
    chain = chained(q, x, cfg["steps"], cfg["n_neighbors"])
    sims |= {f"chain{t}": s for t, s in chain.items()}
    t_auto = None
    if cfg.get("adaptive"):  # walk length per coarse class from the train images alone (label-free)
        support = walk_support(x, cfg["steps"] + [2 * max(cfg["steps"])], cfg["n_neighbors"], seed=cfg["seed"])
        t_auto = plateau_steps(support, len(x))
        sims["chainauto"] = chain[t_auto]
        log.info("class of %d train images: walk reach %s -> t %d", len(x), {t: round(v) for t, v in support.items()}, t_auto)
    df = pd.DataFrame({f"{m}_{name}": v for name, s in sims.items() for m, v in retrieval_scores(s, cos, rel).items()})
    df = df.assign(**{f"gain_{n}": df[f"ap_{n}"] - df.ap_cosine for n in sims if n not in ("random", "cosine")})
    return df if t_auto is None else df.assign(t_auto=t_auto)


def score_dataset(cfg, ds):
    """Retrieval table (with a column `encoder`) of one dataset, and what write_results needs."""
    dcfg = load_config(REPO_ROOT / ds["data_config"])
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    meta = load_labels(derived, dcfg["data_root"], ds["labels"])[["make_id", "fine_id"]]
    ids = {s: load_split(splits_dir, s, labels=ds["labels"]) for s in ("train", "val")}  # conflicting images dropped
    tables = []
    for enc in cfg["encoders"]:
        (xtr, mtr), (xva, mva) = (load(derived, f"{enc}_{ds['crop_size']}", s, meta, ids[s]) for s in ("train", "val"))
        xtr, xva, rng, rows = l2norm(xtr), l2norm(xva), np.random.default_rng(cfg["seed"]), []
        for c in sorted(mtr.make_id.unique()):
            tr, va = (mtr.make_id == c).to_numpy(), (mva.make_id == c).to_numpy()
            fine = mtr.fine_id.to_numpy()[tr]
            if len(np.unique(fine)) < 2:
                log.info("class %s skipped: one subclass", c)
                continue
            rel = mva.fine_id.to_numpy()[va][:, None] == fine[None]  # scoring only
            rows.append(query_table(xva[va], xtr[tr], rel, cfg, rng).assign(coarse=c))
        df = pd.concat(rows, ignore_index=True)
        log.info("%s %s: %d val queries, %d without a same-subclass train image (ignored)", ds["labels"], enc, len(df), df.ap_cosine.isna().sum())
        cols = [c for c in df if c != "coarse"]
        tables.append(bootstrap_table(df, "coarse", cols, cfg["n_boot"], cfg["seed"], cfg["n_jobs"]).assign(encoder=enc))
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    return pd.concat(tables, ignore_index=True), Path(dcfg["reports_root"]) / ds["report_dir"], dataset_hash, splits_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exemplar_gate.yaml")
    cfg = load_config(ap.parse_args().config)
    setup_logging()
    results = [score_dataset(cfg, ds) for ds in cfg["datasets"]]
    if "decision" not in cfg:  # report only (docs/EXPERIMENT_EXEMPLAR.md applies the rule)
        for ds, (table, out, dataset_hash, splits_dir) in zip(cfg["datasets"], results):
            write_results(out, {"retrieval": table}, {**cfg, "labels": ds["labels"]}, cfg["seed"], dataset_hash, splits_dir, split="val")
            log.info("%s\n%s", ds["labels"], table[table.group == "macro"].pivot(index="metric", columns="encoder", values="mean").round(3).to_string())
        return
    macros = [t[(t.group == "macro") & (t.encoder == cfg["encoders"][0])].set_index("metric") for t, *_ in results]

    chains = [f"gain_chain{t}" for t in cfg["steps"]]
    best = macros[0].loc[chains, "mean"].idxmax()  # steps chosen on the first dataset, checked unchanged on the other
    first, others = macros[0].loc[best], [m.loc[best] for m in macros[1:]]
    passed = first["mean"] >= cfg["decision"]["min_gain"] and first["lo"] > 0 and all(o["mean"] >= 0 for o in others)
    verdict = f"{'go' if passed else 'stop'}: {best} mAP gain over cosine " + ", ".join(
        f"{ds['labels']} {m.loc[best, 'mean']:+.3f} [{m.loc[best, 'lo']:+.3f}, {m.loc[best, 'hi']:+.3f}]" for ds, m in zip(cfg["datasets"], macros))
    for ds, (table, out, dataset_hash, splits_dir) in zip(cfg["datasets"], results):
        write_results(out, {"retrieval": table}, {**cfg, "labels": ds["labels"]}, cfg["seed"], dataset_hash, splits_dir, split="val", verdict=verdict)
        log.info("%s\n%s", ds["labels"], table[table.group == "macro"].pivot(index="metric", columns="encoder", values="mean").round(3).to_string())
    log.info("verdict: %s", verdict)


if __name__ == "__main__":
    main()
