"""Full R1-R5 of Conditional (pooled) and of BuCSFR on test with the project's evaluator (scripts/eval_representation.py) and the settings of
the ksub / DINO rows (configs/eval_repr_ksub_<labels>_pool_test.yaml). Nothing is chosen here.

Methods (second argument):
- conditional: rebuilt in memory exactly as in heldout.py (train rows are leave-one-out, so the saved maps alone do not give
  them). It is not written to disk: Entity-30 has 276k x 3901 values per seed.
- bucsfr_head: the saved student head on frozen DINOv3-L (benchmarking_sota/heads.py).
- bucsfr_image: the ResNet-50 trained from images with the authors' code (benchmarking_sota/original_bucsfr), saved features.
Every embedding must reproduce the saved test assignments (centers fitted on train).
Output: test_results/<labels>/s<seed>/r1_r5[_<method>]/*.csv + summary.json."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOTA = ROOT.parent / "benchmarking_sota"
sys.path.insert(0, str(ROOT.parent / "iteration2"))
sys.path.append(str(SOTA))
from common import settings, inputs
from inference import assign_saved
from measure_r15 import replay
from predict import concatenate, train_targets, transform
from validate import features
from eval_representation import repr_tables
from lsgen.data.labels import load_labels
from lsgen.eval.report import write_results
from lsgen.eval.representation import l2norm
from lsgen.utils import load_config, setup_logging, sha256_file


def embedding(cfg, seed, recipe, data, old, workers):
    """((train ids, z), (test ids, z), test coarse labels) of Conditional with the pooled ksub head."""
    (tr, x, y), (te, q, parent) = [inputs(data, recipe, s) for s in ("train", "test")]
    with np.load(old / "trees.npz") as tree:
        assert np.array_equal(tree["ids"], tr) and np.array_equal(tree["y"], y)
        counts, cuts = dict(enumerate(tree["counts"].tolist())), tree["cuts"]
    enc = f'ksub_a2f{recipe["tag"]}_s{seed}_{recipe["crop"].split("_")[-1]}'
    base = concatenate((x, q), [features(Path(data["derived_root"]), enc, s, i) for s, i in (("train", tr), ("test", te))])
    targets = train_targets(base, cuts, y, counts, seed, workers, cfg["head"])
    ztr, zte = transform((x, q), base, targets, y, seed, cfg["head"], "conditional")
    return (tr, ztr), (te, zte), parent


def bucsfr(method, labels, seed, recipe, data):
    (tr, x, _), (te, q, parent) = [inputs(data, recipe, s) for s in ("train", "test")]
    if method == "bucsfr_head":
        folder = SOTA / "results" / labels / f"s{seed}" / "bucsfr"
        return (tr, replay(folder, x)), (te, replay(folder, q)), parent
    folder, z = SOTA / "original_bucsfr/runs" / labels / f"s{seed}", []
    hashes = json.loads((folder / "verified.json").read_text())["hashes"]
    for split, ids in (("train", tr), ("test", te)):
        assert sha256_file(folder / f"{split}.npz") == hashes[f"{split}.npz"]
        with np.load(folder / f"{split}.npz") as f:
            assert np.array_equal(f["ids"], ids)
            z.append(l2norm(f["x"]))
    return (tr, z[0]), (te, z[1]), parent


def saved_run(method, labels, seed):
    """(per-image test assignments, their centers) of the discovery evaluation with the Ward counts."""
    if method == "conditional":
        folder = ROOT / "test_results" / labels / f"s{seed}" / "joint"
        return folder / "conditional.csv.gz", folder / "conditional_centers.npz"
    if method == "bucsfr_head":
        folder = SOTA / "results" / labels / f"s{seed}" / "bucsfr"
        return folder / "ward.csv.gz", folder / "centers.npz"
    folder = SOTA / "original_bucsfr/runs" / labels / f"s{seed}"
    return folder / "queries.csv.gz", folder / "centers.npz"


def main(task, method, workers):
    cfg, seed, _, recipe, data, old = settings(task)
    labels = recipe["labels"]
    out = ROOT / "test_results" / labels / f"s{seed}" / ("r1_r5" if method == "conditional" else f"r1_r5_{method}")
    (tr, ztr), (te, zte), parent = (embedding(cfg, seed, recipe, data, old, workers) if method == "conditional" else
                                    bucsfr(method, labels, seed, recipe, data))
    assignments, centers = saved_run(method, labels, seed)
    saved = pd.read_csv(assignments).set_index("id").loc[te].pred
    agreement = (assign_saved(zte, parent, centers) == saved).mean()
    print(method, labels, seed, zte.shape, "agreement with the saved assignments", agreement, flush=True)
    assert agreement > 0.999  # not exactly 1: more BLAS threads, or CPU instead of GPU, can change the last digits

    ecfg = {**load_config(f"configs/eval_repr_ksub_{labels}_pool_test.yaml"), "n_jobs": workers}
    assert ecfg["split"] == "test" and ecfg["labels"] == labels
    meta = load_labels(Path(data["derived_root"]), data["data_root"], labels)[["make_id", "fine_id"]]
    splits = Path(data["data_root"]) / "splits"
    dataset_hash = json.loads((splits.parent / "manifests/raw_manifest.json").read_text())["manifest_hash"]
    tables = repr_tables(ztr, meta.loc[tr], zte, meta.loc[te], ecfg)
    write_results(out, tables, ecfg, ecfg["seed"], dataset_hash, splits, encoder=f"{method}_s{seed}",
                  split="test", n_train=len(tr), n_test=len(te), dim=zte.shape[1], replay_agreement=float(agreement))


if __name__ == "__main__":
    setup_logging()
    main(int(sys.argv[1]), sys.argv[2], int(os.environ["SLURM_CPUS_PER_TASK"]))
