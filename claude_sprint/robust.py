"""Step 11 of claude_sprint/SPEC.md: the train-image comparisons of step 9 with whole subclasses resampled (within coarse class) instead of images.
Login node, seconds:  python claude_sprint/robust.py --dataset cars"""
import argparse

import numpy as np
import pandas as pd

from common import SPRINT, Data
from lsgen.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
name = ap.parse_args().dataset
data = Data(load_config("claude_sprint/configs/confirm.yaml")["datasets"][name])
per = pd.concat([pd.read_csv(p) for p in sorted((SPRINT / "results/confirm" / name).glob("s*/images.csv"))])
wide = per.groupby(["arm", "coarse", "image"])[["km", "diff"]].mean().unstack("arm")
wide.columns = [f"{a}:{r}" for r, a in wide.columns]
meta = pd.DataFrame({"coarse": data.coarse["train"], "fine": data.fine("train")})
meta["image"] = meta.groupby("coarse").cumcount()
df = meta.set_index(["coarse", "image"]).join(wide, validate="one_to_one")
sums, n = df.groupby(["coarse", "fine"])[list(wide.columns)].sum(), df.groupby(["coarse", "fine"]).size()
main = "chain_cross:km" if name == "cars" else "chain_dino:km"  # the gated method (step 8)
rng, rows = np.random.default_rng(0), []
for other in ("dino:km", "dino:diff", "ksub_a2f:km", "exemplar:km", "exemplar:diff", "chain_dino:km", "chain_cross:km"):
    if other == main:
        continue
    d, boot = sums[main] - sums[other], []
    for c in d.index.unique("coarse"):
        a, m = d[c].to_numpy(), n[c].to_numpy()
        i = rng.integers(len(a), size=(4000, len(a)))
        boot.append(a[i].sum(1) / m[i].sum(1))
    lo, hi = np.quantile(np.mean(boot, 0), [.025, .975])
    point = np.mean([d[c].sum() / n[c].sum() for c in d.index.unique("coarse")])
    seeds = per.groupby(["seed", "arm", "coarse"])[["km", "diff"]].mean().groupby(["seed", "arm"]).mean()
    get = lambda s, key: seeds.loc[(s, key.split(":")[0]), key.split(":")[1]]  # noqa: E731
    rows.append({"against": other, "gain": f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]", "per seed": " ".join(f"{get(s, main) - get(s, other):+.3f}" for s in seeds.index.unique("seed"))})
table = pd.DataFrame(rows)
table.to_csv(SPRINT / "results/confirm" / name / "robust.csv", index=False)
print(f"{name}: {main}, subclasses resampled\n" + table.to_string(index=False))
