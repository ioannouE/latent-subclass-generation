"""Score final-layer representations against the saved iteration 2 reference."""
import os
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from common import settings, inputs
from evaluate import evaluate_pair
from inference import project, assign_saved
from lsgen.utils import sha256_file, write_json
from metrics.eval.score import metadata
from protocol import ROOT, CFG, rows
from stability_test import measure
from validate import features
from pathlib import Path


def recall(x, labels):
    """Global test-set retrieval, excluding the query by identity, averaged over images."""
    ks = [1, 2, 5, 10, 20, 50, 100, 200]
    correct = []
    for left in range(0, len(x), 256):
        idx = np.arange(left, min(left+256, len(x)))
        sim = x[idx] @ x.T
        sim[np.arange(len(idx)), idx] = -np.inf
        near = np.argpartition(-sim, ks[-1]-1, axis=1)[:, :ks[-1]]
        order = np.argsort(-np.take_along_axis(sim, near, axis=1), axis=1)
        matched = labels[np.take_along_axis(near, order, axis=1)] == labels[idx, None]
        correct.append(np.maximum.accumulate(matched, axis=1)[:, np.array(ks)-1])
    return dict(zip([f"R@{k}" for k in ks], np.vstack(correct).mean(0)))


def load_pair(folder, split, ids):
    with np.load(folder / f"{split}.npz") as arr:
        assert np.array_equal(ids, arr["ids"])
        z = arr["x"]
    assert z.shape == (len(ids), 2048) and np.isfinite(z).all()
    return normalize(z, copy=False)


def joint_query(recipe, data, old, seed, te, dino, parent):
    size = recipe["crop"].split("_")[-1]
    pool = features(Path(data["derived_root"]), f'ksub_a2f{recipe["tag"]}_s{seed}_{size}', "test", te)
    joint = project(dino, pool, old/"test/pooled_joint_maps.npz")
    np.testing.assert_array_equal(assign_saved(joint, parent, old/"test/pooled_joint_centers.npz"),
        pd.read_csv(old/"test/assignments.csv.gz").query("method == 'pooled_joint'").set_index("id").loc[te].pred)
    return joint


def evaluate(task):
    base, seed, _, recipe, data, old = settings(task)
    label = recipe["labels"]
    out = ROOT / "runs" / label / f"s{seed}"
    tr, y, _ = rows(data, recipe, "train")
    te, dino, parent = inputs(data, recipe, "test")
    assert not set(tr).intersection(te)
    with np.load(old / "trees.npz") as tree:
        assert np.array_equal(tree["ids"], tr) and np.array_equal(tree["y"], y)
        counts = dict(enumerate(tree["counts"].tolist()))
    x = load_pair(out, "train", tr)
    q = load_pair(out, "test", te)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    table, samples = evaluate_pair(data, label, (tr.tolist(), te), y, parent, (x, q), counts, seed,
                                   workers, base["readout"], out/"centers.npz")
    np.testing.assert_array_equal(assign_saved(q, parent, out/"centers.npz"), samples.set_index("id").loc[te].pred)
    del x
    samples.to_csv(out/"queries.csv.gz", index=False)
    fine = metadata(data, label, te).fine_id.to_numpy()
    scores = Parallel(n_jobs=workers, prefer="threads")(
        delayed(measure)(c, q[parent == c], fine[parent == c]) for c in counts)
    table = table.merge(pd.DataFrame(scores), on="make_id", validate="one_to_one")
    np.testing.assert_allclose(table.recall1, table.recall_check)
    table = table.assign(method="BuCSFR ResNet-50", seed=seed, dataset=label)
    ref = pd.read_csv(old / "r15.csv")
    ref = ref[ref.method.isin(["pooled_joint", "ward_joint", "dino"])].assign(dataset=label)
    assert len(ref) == 3*len(counts)
    for _, baseline in ref.groupby("method"):
        np.testing.assert_array_equal(table.sort_values("make_id").k, baseline.sort_values("make_id").k)
    combined = pd.concat([table, ref], ignore_index=True)
    combined.to_csv(out/"classes.csv", index=False)
    joint = joint_query(recipe, data, old, seed, te, dino, parent)
    with threadpool_limits(limits=workers, user_api="blas"):
        global_scores = [dict(method=m, dataset=label, seed=seed, **recall(z, fine))
                         for m, z in [("BuCSFR ResNet-50", q), ("pooled_joint", joint)]]
    pd.DataFrame(global_scores).to_csv(out/"global.csv", index=False)
    write_json(out/"verified.json", dict(job=os.environ["SLURM_JOB_ID"], source=CFG["source"],
               hashes={p: sha256_file(out/p) for p in ["train.npz", "test.npz", "classes.csv", "global.csv"]}))
    print(combined.groupby("method")[["acc", "ap", "recall1", "acc_oracle", "ari_boot"]].mean())


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
