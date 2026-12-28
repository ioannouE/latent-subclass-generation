"""Mechanism ablations on cached DINO and original pooled a2f features."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "iteration2"
sys.path.insert(0, str(PREV))
from common import settings, inputs
from evaluate import evaluate_pair
from inference import assign_saved
from predict import concatenate, regression, train_targets, transform
from validate import features
from lsgen.utils import load_config, sha256_file

CONFIG = ROOT / "configs/ablation.yaml"


def build(name, idx, workers):
    config = load_config(CONFIG)
    assert config["split"] == "val"
    task = config["tasks"][idx]
    cfg, seed, _, recipe, data, old = settings(task)
    label = recipe["labels"]
    assert label in ("maskcon_new", "cifar100")
    out = ROOT / "results" / label / f"s{seed}" / name
    out.mkdir(exist_ok=True, parents=True)
    (tr, x, y), (va, q, parent) = [inputs(data, recipe, s) for s in ("train", "val")]
    assert not set(tr).intersection(va)
    with np.load(old / "trees.npz") as tree:
        assert np.array_equal(tree["ids"], tr) and np.array_equal(tree["y"], y)
        counts, cuts = dict(enumerate(tree["counts"].tolist())), tree["cuts"]
    enc = f'ksub_a2f{recipe["tag"]}_s{seed}_{recipe["crop"].split("_")[-1]}'
    ksub = tuple(features(Path(data["derived_root"]), enc, s, rows)
                 for s, rows in zip(("train", "val"), (tr, va)))
    dino = x, q
    params = cfg["head"]
    coarse = np.eye(len(counts), dtype="f")[y]
    base = concatenate(dino, ksub)
    manifest = dict(label=label, seed=seed, task=task, split="val", encoder=enc, train=len(tr),
                    queries=len(va), job=os.environ.get("SLURM_JOB_ID"), config=sha256_file(CONFIG),
                    source=sha256_file(Path(__file__)), trees=sha256_file(old/"trees.npz"),
                    pilot=sha256_file(old/"pilot/scores.csv"), widths={}, head=params, readout=cfg["readout"])
    targets = None
    if name != "single":
        targets = train_targets(base, cuts, y, counts, seed, workers, params)
        assert np.array_equal(targets[1][:, :len(counts)], coarse)
    scores = []
    for method in config["groups"][name]:
        print(label, seed, method, flush=True)
        if method in ("dino_joint", "ksub_joint"):
            bank = dino if method == "dino_joint" else ksub
            single = train_targets(bank, cuts, y, counts, seed, workers, params)
            pair = transform(bank, bank, single, y, seed, params, "joint", out/f"{method}_maps.npz")
        elif method in ("pooled_joint", "conditional", "shuffled"):
            variant = "joint" if method == "pooled_joint" else method
            pair = transform(dino, base, targets, y, seed, params, variant, out/f"{method}_maps.npz")
        else:
            bank = dino if method == "dino_coarse" else base
            pair = blocks(method, bank, dino, targets, coarse, params, seed, out)
        width = pair[0].shape[1]
        assert width == pair[1].shape[1]
        for z in pair:
            np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1., atol=1e-5)
        manifest["widths"][method] = width
        centers = out/f"{method}_centers.npz"
        table, samples = evaluate_pair(data, label, (tr, va), y, parent, pair, counts, seed, workers,
                                       cfg["readout"], centers)
        np.testing.assert_array_equal(assign_saved(pair[1], parent, centers), samples.set_index("id").loc[va].pred)
        samples.to_csv(out/f"{method}.csv.gz", index=False)
        scores.append(table.assign(method=method, seed=seed))
        print(table[["ap","acc"]].mean().to_dict(), flush=True)
        del pair
    pd.concat(scores).to_csv(out/"scores.csv", index=False)
    manifest["scores"] = sha256_file(out/"scores.csv")
    (out/"run.json").write_text(json.dumps(manifest, indent=2))


def blocks(method, bank, dino, targets, coarse, params, seed, out):
    """Keep the parent block fixed. Single fine branches retain the full fine weight."""
    parent, beta = regression(bank, coarse, params["penalty"])
    fine, mapping = (None, None), {}
    if method == "tree_only":
        fine, mapping["tree"] = regression(dino, targets[0], params["penalty"])
    elif method == "prototype_only":
        fine, mapping["prototypes"] = regression(bank, targets[1][:, coarse.shape[1]:], params["penalty"])
    elif method == "random_width":
        width = targets[0].shape[1] + targets[1].shape[1] - coarse.shape[1]
        mapping["projection"] = np.random.default_rng(seed).standard_normal((bank[0].shape[1], width), dtype="f")
        fine = tuple(z @ mapping["projection"] for z in bank)
    else:
        assert method in ("concat_coarse", "dino_coarse")
    np.savez(out/f"{method}_maps.npz", parent=beta, **mapping)
    result = []
    for z, p, f in zip(bank, parent, fine):
        pieces = [z, params["coarse"] * normalize(p.clip(0))]
        if f is not None:
            pieces.append(params["fine"] * normalize(f.clip(0)))
        result.append(normalize(np.column_stack(pieces)))
    return tuple(result)


if __name__ == "__main__":
    group, idx = divmod(int(sys.argv[1]), len(load_config(CONFIG)["tasks"]))
    build(list(load_config(CONFIG)["groups"])[group], idx, int(os.environ["SLURM_CPUS_PER_TASK"]))
