"""Full R1-R5 of Conditional (pooled) on test with the project's evaluator (scripts/eval_representation.py) and the settings of
the ksub / DINO rows (configs/eval_repr_ksub_<labels>_pool_test.yaml). Nothing is chosen here.

The embedding is rebuilt in memory exactly as in heldout.py (train rows are leave-one-out, so the saved maps alone do not give
them) and must reproduce the saved test assignments. It is not written to disk: Entity-30 has 276k x 3901 values per seed.
Output: test_results/<labels>/s<seed>/r1_r5/*.csv + summary.json."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "iteration2"))
from common import settings, inputs
from inference import assign_saved
from predict import concatenate, train_targets, transform
from validate import features
from eval_representation import repr_tables
from lsgen.data.labels import load_labels
from lsgen.eval.report import write_results
from lsgen.utils import load_config, setup_logging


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


def main(task, workers):
    cfg, seed, _, recipe, data, old = settings(task)
    labels = recipe["labels"]
    run = ROOT / "test_results" / labels / f"s{seed}"
    (tr, ztr), (te, zte), parent = embedding(cfg, seed, recipe, data, old, workers)
    saved = pd.read_csv(run / "joint/conditional.csv.gz").set_index("id").loc[te].pred
    agreement = (assign_saved(zte, parent, run / "joint/conditional_centers.npz") == saved).mean()
    print(labels, seed, zte.shape, "agreement with the saved assignments", agreement, flush=True)
    assert agreement > 0.999  # not exactly 1: more BLAS threads than in heldout.py can change the last digits

    ecfg = {**load_config(f"configs/eval_repr_ksub_{labels}_pool_test.yaml"), "n_jobs": workers}
    assert ecfg["split"] == "test" and ecfg["labels"] == labels
    meta = load_labels(Path(data["derived_root"]), data["data_root"], labels)[["make_id", "fine_id"]]
    splits = Path(data["data_root"]) / "splits"
    dataset_hash = json.loads((splits.parent / "manifests/raw_manifest.json").read_text())["manifest_hash"]
    tables = repr_tables(ztr, meta.loc[tr], zte, meta.loc[te], ecfg)
    write_results(run / "r1_r5", tables, ecfg, ecfg["seed"], dataset_hash, splits, encoder=f"conditional_pooled_s{seed}",
                  split="test", n_train=len(tr), n_test=len(te), dim=zte.shape[1], replay_agreement=float(agreement))


if __name__ == "__main__":
    setup_logging()
    main(int(sys.argv[1]), int(os.environ["SLURM_CPUS_PER_TASK"]))
