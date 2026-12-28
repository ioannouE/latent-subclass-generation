"""Shared pieces of the sprint: loading (coarse labels and frozen features), the K-free and clustering scores, and the paired bootstrap."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from lsgen.data.labels import coarse_classes, load_labels
from lsgen.data.splits import load_split
from lsgen.eval.representation import hungarian_correct
from lsgen.eval.retrieval import retrieval_scores
from lsgen.features.extract import read_csv
from lsgen.utils import REPO_ROOT, load_config, provenance, write_json

SPRINT = REPO_ROOT / "claude_sprint"


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def read_features(path, ids):
    """(N, D) float32 L2-normalised features, rows in the order of ids."""
    files, x = read_csv(path)
    return l2(pd.DataFrame(x, index=[f[:-4] for f in files]).loc[ids].to_numpy(np.float32))


class Data:
    """One dataset: ids, coarse labels and frozen features of train / val. Fine labels only through `fine` (scoring and oracle arms)."""

    def __init__(self, ds):
        self.ds, dcfg = ds, load_config(REPO_ROOT / ds["data_config"])
        self.derived, self.splits = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
        self._labels = load_labels(self.derived, dcfg["data_root"], ds["labels"])
        self.classes = coarse_classes(dcfg["data_root"], ds["labels"])
        self.ids = {s: load_split(self.splits, s, labels=ds["labels"]) for s in ("train", "val")}
        self.coarse = {s: self._labels.make_id.loc[i].to_numpy() for s, i in self.ids.items()}
        self.f = {s: self.features(ds["backbone"], s) for s in self.ids}

    def features(self, run, split):
        return read_features(self.derived / "features" / f"{run}_{self.ds['size']}" / f"{split}.csv", self.ids[split])

    def views(self):
        """(V, N, D) cached augmented views of the train images."""
        d = self.derived / "features" / f"{self.ds['backbone']}_{self.ds['size']}_views"
        return np.stack([read_features(d / f"view{v}.csv", self.ids["train"]) for v in range(self.ds["views"])])

    def fine(self, split):
        return self._labels.fine_id.loc[self.ids[split]].to_numpy()

    def pooled_k(self, seed):
        """The repo's pooled K-hat on frozen train features (label-free; reports/**/kest_pool_*_val/per_class.csv)."""
        t = pd.read_csv(REPO_ROOT / self.ds["khat"])
        return t[(t.estimator == "sil_pool") & (t.seed == seed)].set_index("make_id").k.sort_index().to_numpy()

    def true_k(self):
        return self.classes.K_c.sort_index().to_numpy()


def readout(xtr, xva, k, seed):
    """ksub's frozen readout: k-means on train, val images to the nearest normalised centroid."""
    mu = l2(KMeans(int(k), n_init=10, random_state=seed).fit(xtr).cluster_centers_)
    return (xtr @ mu.T).argmax(1), (xva @ mu.T).argmax(1)


def class_scores(xtr, xva, ytr, yva, k_hat, k_true, seed):
    """Per val image of one coarse class: correct under the readout with K-hat and true K, and AP / p@5 of retrieval in the train images."""
    cos = xva @ xtr.T
    r = retrieval_scores(cos, cos, yva[:, None] == ytr[None])
    out = {"map": r["ap"], "p5": r["p5"]}
    for name, k in (("acc", k_hat), ("acc_true_k", k_true)):
        out[name] = hungarian_correct(yva, readout(xtr, xva, k, seed)[1]).astype(float)
    return pd.DataFrame(out)


def macro(df, cols, by="coarse"):
    return df.groupby(by)[cols].mean().mean()


def paired_bootstrap(a, b, coarse, n_boot=1000, seed=0):
    """Macro mean of a - b over coarse classes with a 95% CI; images resampled within class, cluster matching fixed."""
    d, rng = np.asarray(a) - np.asarray(b), np.random.default_rng(seed)
    groups = [d[coarse == c] for c in np.unique(coarse)]
    groups = [g[~np.isnan(g)] for g in groups]
    boot = np.mean([g[rng.integers(len(g), size=(n_boot, len(g)))].mean(1) for g in groups], 0)
    return float(np.mean([g.mean() for g in groups])), *np.quantile(boot, [.025, .975]).tolist()


def save(out, tables, cfg, **extra):
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "run.json", {**provenance(cfg), "split": "val", **extra})
