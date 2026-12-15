"""DeepDPM (Ronen, Finder, Freifeld, CVPR 2022; official code, unmodified, in external/DeepDPM) inside each coarse class on frozen features
(docs/EXPERIMENT_EXEMPLAR.md, M1). Per PCA dimension, seed and coarse class: PCA of the class's train features, DeepDPM.py with the repo's default
settings on them (it infers K), then argmax of its clustering net for the train, val and test images. Coarse labels only. CPU:
    CONFIG=configs/deepdpm_maskcon_new.yaml sbatch slurm/run_deepdpm.sh
Output: <derived_root>/deepdpm/<backbone><tag>_d<dim>_s<seed>.csv (id, split, make_id, cluster), scored by scripts/summarize_deepdpm.py.
"""
import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.utils import REPO_ROOT, load_config, provenance, setup_logging, write_json
from train_geosub import load_features

EXTERNAL = REPO_ROOT / "external"


def cluster(x, dim, seed, external):
    """{split: cluster ids} of one coarse class. x: {split: (n, D) array}; only x["train"] is fitted, the other splits are only assigned."""
    sys.path[:0] = [str(external / "DeepDPM"), str(external / "deepdpm_libs")]
    import DeepDPM
    import pytorch_lightning as pl
    from sklearn.preprocessing import Normalizer
    torch.set_num_threads(1)
    pca = PCA(dim, random_state=0).fit(x["train"])
    models, net_class, data_class = [], DeepDPM.ClusterNetModel, DeepDPM.CustomDataset

    class TrainOnly(data_class):  # no test loader (DeepDPM only logs on it), no worker processes (the data are in memory)
        def get_loaders(self):
            return torch.utils.data.DataLoader(self.get_train_data(), batch_size=self.args.batch_size, shuffle=True), None

    def keep_model(**kwargs):  # DeepDPM.py returns only the train assignment; the trained net is needed for val / test
        models.append(net_class(**kwargs))
        return models[-1]

    DeepDPM.ClusterNetModel, DeepDPM.CustomDataset = keep_model, TrainOnly
    try:
        with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "w") as null:
            torch.save(torch.from_numpy(pca.transform(x["train"])).float(), f"{tmp}/train_data.pt")
            sys.argv = ["DeepDPM.py", "--dir", tmp, "--offline", "--seed", str(seed)]
            pl.seed_everything(seed)  # DeepDPM.py ignores --seed 0
            with contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
                DeepDPM.train_cluster_net()
    finally:
        DeepDPM.ClusterNetModel, DeepDPM.CustomDataset = net_class, data_class
    with torch.no_grad():  # DeepDPM's input normalisation (--transform_input_data normalize)
        return {s: models[0](torch.from_numpy(Normalizer().fit_transform(pca.transform(v))).float()).argmax(1).numpy() for s, v in x.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    make_of = load_labels(derived, dcfg["data_root"], cfg["labels"]).make_id  # coarse labels only
    ids = {s: np.array(load_split(splits_dir, s, labels=cfg["labels"])) for s in ("train", "val", "test")}  # conflicting images dropped
    logging.info("images per split after excluding conflicting ones: %s", {s: len(v) for s, v in ids.items()})
    feats = {s: load_features(derived / "features" / f"{cfg['backbone']}_{cfg['crop'].split('_')[-1]}" / f"{s}.csv", v).numpy() for s, v in ids.items()}
    make = {s: make_of.loc[v].to_numpy() for s, v in ids.items()}

    def job(dim, seed, c):
        sel = {s: make[s] == c for s in ids}
        out = cluster({s: feats[s][sel[s]] for s in ids}, dim, seed, EXTERNAL)
        return pd.concat([pd.DataFrame({"id": ids[s][sel[s]], "split": s, "make_id": c, "cluster": out[s]}) for s in ids]).assign(dim=dim, seed=seed)

    jobs = [delayed(job)(dim, seed, c) for dim in cfg["dims"] for seed in cfg["seeds"] for c in np.unique(make["train"])]
    runs = pd.concat(Parallel(n_jobs=cfg["n_jobs"], verbose=10)(jobs))
    (derived / "deepdpm").mkdir(exist_ok=True)
    for (dim, seed), d in runs.groupby(["dim", "seed"]):
        out = derived / "deepdpm" / f"{cfg['backbone']}{cfg['tag']}_d{dim}_s{seed}"
        d.drop(columns=["dim", "seed"]).to_csv(f"{out}.csv", index=False)
        write_json(f"{out}.json", {**provenance(cfg, int(seed), dataset_hash), "dim": int(dim), "code": "github.com/BGU-CS-VIL/DeepDPM 95c9376"})


if __name__ == "__main__":
    main()
