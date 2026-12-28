"""Step 9 of claude_sprint/SPEC.md: groups of the train images in each embedding against the hidden subclasses (scoring only). One seed per call. CPU:
    SCRIPT=confirm CONFIG=claude_sprint/configs/confirm.yaml sbatch claude_sprint/slurm/cpu.sh     # then --collect
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from common import SPRINT, Data, macro, paired_bootstrap, readout, save
from lsgen.eval.clustering import diffusion_fit
from lsgen.eval.representation import hungarian_correct
from lsgen.utils import load_config


def groups(c, x, y, k, seed):
    z = PCA(min(50, len(x) - 1), random_state=seed).fit_transform(x)
    return pd.DataFrame({"coarse": c, "image": np.arange(len(x)), "km": hungarian_correct(y, readout(x, x[:1], k, seed)[0]).astype(float),
                         "diff": hungarian_correct(y, diffusion_fit(z, k, seed)).astype(float)})


def run(cfg, name, seed):
    data, out = Data(cfg["datasets"][name]), []
    tr, y, k = data.coarse["train"], data.fine("train"), data.pooled_k(seed)
    with Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for arm, enc in {"dino": data.ds["backbone"], **data.ds["references"], **{a: f"claude_{a}_s{{seed}}" for a in cfg["arms"]}}.items():
            x = data.features(enc.format(seed=seed), "train")
            out.append(pd.concat(pool(delayed(groups)(c, x[tr == c], y[tr == c], int(k[c]), seed) for c in np.unique(tr))).assign(arm=arm, seed=seed))
            print(arm, macro(out[-1], ["km", "diff"]).round(4).to_dict(), flush=True)
    save(SPRINT / "results/confirm" / name / f"s{seed}", {"images": pd.concat(out)}, cfg, seed=seed)


def collect(cfg, name):
    per = pd.concat([pd.read_csv(p) for p in sorted((SPRINT / "results/confirm" / name).glob("s*/images.csv"))])
    mean = per.groupby(["arm", "coarse", "image"], sort=False)[["km", "diff"]].mean().reset_index()
    arms = {a: t.sort_values(["coarse", "image"]).reset_index(drop=True) for a, t in mean.groupby("arm", sort=False)}
    refs = ["dino", *cfg["datasets"][name]["references"]]
    best = max(((a, r) for a in refs for r in ("km", "diff")), key=lambda t: macro(arms[t[0]], [t[1]]).iloc[0])
    rows = []
    for a, t in arms.items():
        row = {"arm": a}
        for r in ("km", "diff"):
            row[r] = round(macro(t, [r]).iloc[0], 4)
            for label, ref in (("best_ref", arms[best[0]][best[1]]), ("chain_dino", arms["chain_dino"][r])):
                row[f"{r}-{label}"] = "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired_bootstrap(t[r], ref, t.coarse.to_numpy()))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(SPRINT / "results/confirm" / name / "summary.csv", index=False)
    print(f"{name}, train images, {per.seed.nunique()} seeds; best reference {best[0]}:{best[1]}\n" + table.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="claude_sprint/configs/confirm.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    config = load_config(args.config)
    collect(config, args.dataset) if args.collect else run(config, args.dataset, args.seed)
