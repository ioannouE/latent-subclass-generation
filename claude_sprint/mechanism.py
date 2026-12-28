"""Step 10 of claude_sprint/SPEC.md: is the Cars gain of the cross-class similarity larger for subclasses whose make also occurs in other body types?
Diagnostic, uses fine labels and makes. Login node, seconds:  python claude_sprint/mechanism.py"""
import numpy as np
import pandas as pd

from common import SPRINT, Data
from lsgen.data.labels import load_labels
from lsgen.utils import REPO_ROOT, load_config

cfg = load_config("claude_sprint/configs/confirm.yaml")
data, dcfg = Data(cfg["datasets"]["cars"]), load_config(REPO_ROOT / "configs/data.yaml")
ids = data.ids["train"]
meta = pd.DataFrame({"coarse": data.coarse["train"], "fine": data.fine("train"), "make": load_labels(dcfg["derived_root"], dcfg["data_root"], "make").make_id.loc[ids].to_numpy()})
meta["image"] = meta.groupby("coarse").cumcount()
per = pd.concat([pd.read_csv(p) for p in sorted((SPRINT / "results/confirm/cars").glob("s*/images.csv"))])
km = per.groupby(["arm", "coarse", "image"]).km.mean().unstack("arm").reset_index()
df = meta.merge(km, on=["coarse", "image"], validate="one_to_one")
df["elsewhere"] = df.groupby("make").make.transform("size") - df.groupby(["make", "coarse"]).make.transform("size")
sub = df.groupby("fine").agg(coarse=("coarse", "first"), elsewhere=("elsewhere", "first"), cross=("chain_cross", "mean"), dino=("chain_dino", "mean"))
sub["gain"] = sub.cross - sub.dino
rng, high = np.random.default_rng(0), sub.elsewhere > sub.elsewhere.median()
boot = lambda g: "{:+.3f} [{:+.3f}, {:+.3f}]".format(g.mean(), *np.quantile(rng.choice(g, (2000, len(g))).mean(1), [.025, .975]))  # noqa: E731
a, b = sub.gain[high].to_numpy(), sub.gain[~high].to_numpy()
d = rng.choice(a, (2000, len(a))).mean(1) - rng.choice(b, (2000, len(b))).mean(1)
print("median images of the make in other body types:", sub.elsewhere.median(), "| subclasses above / not above:", high.sum(), (~high).sum())
print("gain, make common elsewhere:", boot(a), "| make rare elsewhere:", boot(b), "| difference {:+.3f} [{:+.3f}, {:+.3f}]".format(a.mean() - b.mean(), *np.quantile(d, [.025, .975])))
print("make absent elsewhere:", int((sub.elsewhere == 0).sum()), "subclasses, gain", boot(sub.gain[sub.elsewhere == 0].to_numpy()))
print("Spearman of gain and count:", round(sub.gain.corr(sub.elsewhere, method="spearman"), 3))
print("subclasses found (>= 50%): DINO-space", int((sub.dino >= .5).sum()), "cross", int((sub.cross >= .5).sum()), "of", len(sub))
names = data.classes.coarse_name
print(df.groupby("coarse")[["dino", "ksub_a2f", "exemplar", "chain_dino", "chain_cross"]].mean().round(3).assign(name=names).to_string())
