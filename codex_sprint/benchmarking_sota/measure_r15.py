"""Replay saved student embeddings for iteration 2's oracle R2 and R5 diagnostics."""
import json
import os
from pathlib import Path
import sys

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import torch
from torch import nn

from common import inputs, settings
from heads import embed
from lsgen.utils import load_config, sha256_file
from metrics.eval.score import metadata
from stability_test import measure

ROOT = Path(__file__).resolve().parent


def replay(folder, x):
    run = json.loads((folder / "run.json").read_text())
    for key, name in (("head", "head.pt"), ("scores", "scores.csv")):
        assert sha256_file(folder / name) == run[key]
    cfg = run["config"]
    width = cfg["hidden"]
    net = nn.Sequential(nn.Linear(x.shape[1], width), nn.LayerNorm(width), nn.GELU(),
                        nn.Linear(width, cfg["dim"]))
    weights = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)["model"]
    net.load_state_dict({k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")})
    return embed(net.eval(), torch.from_numpy(x)).numpy()


def main(task):
    cfg = load_config(ROOT / "configs/phase_b.yaml")
    base, seed, _, recipe, data, _ = settings(task)
    assert all(cfg[k] == base[k] for k in ("datasets", "seeds"))
    ids, x, parent = inputs(data, recipe, "test")
    label = recipe["labels"]
    fine = metadata(data, label, ids).fine_id.to_numpy()
    out = ROOT / "results" / label / f"s{seed}"
    rows = []
    for method in cfg["heads"]:
        folder = out / method
        z = replay(folder, x)
        raw = pd.read_csv(folder / "scores.csv")
        raw = raw[raw.method == method + "_ward"]
        scores = Parallel(n_jobs=int(os.environ["SLURM_CPUS_PER_TASK"]), prefer="threads")(
            delayed(measure)(c, z[parent == c], fine[parent == c]) for c in np.unique(parent))
        table = raw.merge(pd.DataFrame(scores), on="make_id", validate="one_to_one")
        assert len(table) == len(scores) and (table.seed == seed).all()
        table["recall_delta"] = (table.recall_check - table.recall1).abs()
        print(label, seed, method, table.ari_boot.mean(), table.recall_delta.max())
        rows.append(table)
    pd.concat(rows).to_csv(out / "r15.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
