"""Shared configuration and input checks for iteration 2."""
import os
from pathlib import Path

import numpy as np
from lsgen.data.labels import scheme
from lsgen.data.splits import load_split
from lsgen.utils import load_config, provenance, sha256_file, write_json
from validate import features
from metrics.eval.score import coarse

ROOT = Path(__file__).resolve().parent


def settings(task):
    cfg = load_config(ROOT / "configs/experiment.yaml")
    seed_index, pos = divmod(task, len(cfg["datasets"]))
    seed, labels = cfg["seeds"][seed_index], cfg["datasets"][pos]
    paths = load_config(ROOT / f"configs/{labels}.yaml")
    recipe = load_config(paths["recipe"])
    assert recipe["labels"] == labels and recipe["k"] == "khat"
    data = load_config(recipe["data_config"])
    out = ROOT / "results" / labels / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    return cfg, seed, paths, recipe, data, out


def inputs(data, recipe, split):
    labels = recipe["labels"]
    ids = load_split(Path(data["data_root"]) / "splits", split, labels=labels)
    y = coarse(data, labels, ids).astype(np.int64)
    size = recipe["crop"].split("_")[-1]
    x = features(Path(data["derived_root"]), f'{recipe["backbone"]}_{size}', split, ids)
    assert np.isfinite(x).all() and len(ids) == len(y) == len(x)
    return ids, x, y


def record(task, stage, **details):
    cfg, seed, paths, recipe, data, out = settings(task)
    splits = Path(data["data_root"]) / "splits"
    excluded = splits / scheme(recipe["labels"])["exclude"]
    files = [*ROOT.glob("*.py"), *ROOT.parent.glob("*.py"), *ROOT.parent.glob("metrics/eval/*.py"),
             Path("scripts/train_ksub.py"), *Path("lsgen/methods/repr/ksub").glob("*.py")]
    write_json(out / f"{stage}.json", {
        **provenance(cfg, seed), "job": os.environ.get("SLURM_JOB_ID"), "task": task,
        "recipe": recipe, "paths": paths, "exclude_sha256": sha256_file(excluded),
        "code": {str(p): sha256_file(p) for p in files}, **details})
