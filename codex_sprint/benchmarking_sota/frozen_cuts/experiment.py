"""One task per dataset, seed and feature space. Parent fits are independent."""
import json
import os
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize

from common import settings, inputs
from lsgen.data.labels import coarse_classes
from lsgen.eval.representation import hungarian_correct
from lsgen.utils import load_config, provenance, sha256_file, write_json
from metrics.eval.score import metadata
from placements import compare

ROOT = Path(__file__).resolve().parent
CFG = load_config(ROOT / "experiment.yaml")


def metrics(y, pred, k, true_k):
    hits = hungarian_correct(y, pred)
    recovery = np.array([hits[y == f].mean() for f in np.unique(y)])
    return dict(k=k, true_k=true_k, k_mae=abs(k-true_k), exact=int(k == true_k),
                occupied=len(np.unique(pred)), acc=hits.mean(), coverage=(recovery >= .5).mean(),
                macro_recall=recovery.mean(), ari=adjusted_rand_score(y, pred),
                nmi=normalized_mutual_info_score(y, pred))


def fit_parent(c, x, q, seed, params, strength, pooled, persistent, oracle, out):
    initial, steps, counts, predictions = compare(x, q, seed, params, CFG["initialization"],
                                                   strength, pooled, persistent, oracle)
    assert list(counts) == CFG["counts"]
    np.savez_compressed(out/f"tree_{c}.npz", initial=initial, steps=steps)
    block = np.stack([[predictions[k][name] for name in CFG["placements"]] for k in counts.values()])
    assert block.shape == (len(counts), len(CFG["placements"]), len(q))
    forced = [int((steps[:len(steps)+1-k, 2] <= 0).sum()) for k in counts.values()]
    print("parent", c, counts, "nonpositive merges", forced, flush=True)
    return block, list(counts.values()), forced


def run(index):
    space, task = divmod(index, len(CFG["datasets"])*len(CFG["seeds"]))
    dim = CFG["spaces"][space]
    base, seed, _, recipe, data, old = settings(task)
    label = recipe["labels"]
    assert all(CFG[key] == base[key] for key in ("datasets", "seeds"))
    assert recipe["backbone"] == "dinov3_large"
    out = ROOT / "results" / f"d{dim}" / label / f"s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    print(label, seed, dim, flush=True)
    ids, x, y = inputs(data, recipe, "train")
    with np.load(old/"trees.npz") as tree:
        assert np.array_equal(ids, tree["ids"]) and np.array_equal(y, tree["y"])
        persistent = tree["counts"].tolist()
    saved = json.loads((old/"estimate.json").read_text())
    assert saved["counts"] == persistent and saved["seed"] == seed and not saved["fallback"]
    pooled = saved["pooled"]
    # Only the scalar oracle budget is read here. Hidden assignments stay in scoring.
    oracle = coarse_classes(data["data_root"], label).sort_index().K_c.astype(int).tolist()
    assert len(oracle) == len(persistent) == len(pooled) == len(set(y))
    queries = [inputs(data, recipe, split) for split in CFG["splits"]]
    names = np.concatenate([a for a, _, _ in queries])
    assert len(set(names)) == len(names) and not set(ids).intersection(names)
    q = np.vstack([z for _, z, _ in queries])
    parent = np.concatenate([c for _, _, c in queries])
    assert x.shape[1] == q.shape[1] == 1024
    if dim != x.shape[1]:
        reducer = PCA(dim, svd_solver="randomized", random_state=CFG["pca_seed"]).fit(x)
        x, q = normalize(reducer.transform(x)), normalize(reducer.transform(q))
        np.savez(out/"pca.npz", mean=reducer.mean_, components=reducer.components_)
    for z in (x, q):
        assert np.isfinite(z).all()
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
    strength = base["head"]["strength"]
    parts = Parallel(n_jobs=int(os.environ["SLURM_CPUS_PER_TASK"]), verbose=10)(
        delayed(fit_parent)(c, x[y == c], q[parent == c], seed, CFG["entropy"][label], strength,
                            pooled[c], persistent[c], oracle[c], out) for c in range(len(oracle)))
    pred = np.full((len(CFG["counts"]), len(CFG["placements"]), len(q)), -1, dtype=np.int32)
    for c, (block, counts, _) in enumerate(parts):
        assert np.all(block >= 0) and np.all(block < np.array(counts)[:, None, None])
        pred[:, :, parent == c] = block
    assert pred.min() >= 0
    np.savez_compressed(out/"predictions.npz", train=ids, train_parent=y, ids=names, parent=parent,
                        pred=pred, counts=[p[1] for p in parts], splits=[len(a) for a, _, _ in queries])
    scores = []
    offset = 0
    for split, (keys, _, coarse) in zip(CFG["splits"], queries):
        fine = metadata(data, label, keys).fine_id.to_numpy()
        for c, (_, counts, forced) in enumerate(parts):
            ix = np.flatnonzero(coarse == c)
            assert len(ix) and len(np.unique(fine[ix])) <= oracle[c]
            for i, count in enumerate(CFG["counts"]):
                for j, placement in enumerate(CFG["placements"]):
                    result = metrics(fine[ix], pred[i, j, ix+offset], counts[i], oracle[c])
                    scores.append(dict(dataset=label, dim=dim, seed=seed, split=split, make_id=c,
                                       count=count, placement=placement, n=len(ix), **result,
                                       nonpositive=forced[i] if placement == "bucsfr" else 0))
        offset += len(keys)
    table = pd.DataFrame(scores)
    assert table.acc.notna().all() and table.query("count == 'oracle'").exact.eq(1).all()
    table.to_csv(out/"scores.csv", index=False)
    write_json(out/"run.json", dict(**provenance(CFG, seed), task=index, job=os.environ["SLURM_JOB_ID"],
               strength=strength, encoder=recipe["backbone"], trees=sha256_file(old/"trees.npz"),
               estimate=sha256_file(old/"estimate.json"), scores=sha256_file(out/"scores.csv"),
               predictions=sha256_file(out/"predictions.npz"),
               source={p.name: sha256_file(p) for p in ROOT.glob("*.py")}))
    print("complete", label, seed, dim, len(scores))


if __name__ == "__main__":
    run(int(sys.argv[1]))
