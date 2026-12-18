"""Rebuild deleted embedding CSVs of the runs whose head was trained on cached frozen features (ksub, exemplar, geosub: z = norm(f + g(f))),
from the run's checkpoint and the manifest next to the CSV. To free space delete only the .csv files of a run and keep its .json manifests:
    rm <derived_root>/features/<run>_<size>/*.csv
    FOLDERS="<derived_root>/features/<run>_<size> ..." sbatch slurm/reembed.sh
Every <split>.json of a folder without its <split>.csv is rebuilt (existing CSVs are left alone). Needs <derived_root>/repr_models/<run>.pt and the
frozen features of the run's backbone. CPU. The values equal the deleted ones up to the last of the 6 written digits (those were computed on a GPU).
"""
import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path

import torch

from lsgen.data.labels import scheme
from lsgen.data.splits import load_split
from lsgen.features.extract import write_csv
from lsgen.methods.repr.ksub.model import head
from lsgen.utils import REPO_ROOT, load_config, setup_logging, sha256_file
from train_geosub import load_features

log = logging.getLogger("reembed")
FAMILIES = ("ksub", "exemplar", "geosub")  # their embedding is a function of the frozen features and the residual head g only


@lru_cache(maxsize=None)
def frozen_features(data_config, labels, name, split):
    """(ids, features) of the split under the label scheme, as the training scripts load them; fails if the exclusion list has changed since."""
    dcfg = load_config(REPO_ROOT / data_config)
    splits_dir = Path(dcfg["data_root"]) / "splits"
    ids = load_split(splits_dir, split, labels=labels)
    return ids, load_features(Path(dcfg["derived_root"]) / "features" / name / f"{split}.csv", ids), sha256_file(splits_dir / scheme(labels)["exclude"])


def embed(manifest):
    """(ids, z) of the manifest's run and split: the saved head applied to the frozen features."""
    m = json.loads(Path(manifest).read_text())
    if m.get("family") not in FAMILIES:
        raise ValueError(f"{manifest}: family {m.get('family')} is not a head on frozen features")
    cfg = m["config"]
    ids, f, exclude_sha = frozen_features(cfg["data_config"], cfg["labels"], f"{m['backbone']}_{m['crop'].split('_')[-1]}", m["split"])
    if exclude_sha != m["exclude_sha256"]:
        raise ValueError(f"{manifest}: the exclusion list has changed since the run")
    ckpt = torch.load(Path(load_config(REPO_ROOT / cfg["data_config"])["derived_root"]) / "repr_models" / f"{m['encoder']}.pt", map_location="cpu")
    g = {k[2:]: v for k, v in ckpt.get("head", ckpt).items() if k.startswith("g.")}  # ksub / exemplar: under "head"; geosub: the model's state
    net = head(f.shape[1], g["0.weight"].shape[0])
    net.g.load_state_dict(g)
    with torch.no_grad():
        z = net.eval()(f).numpy()
    if z.shape != (m["n"], m["dim"]):
        raise ValueError(f"{manifest}: rebuilt {z.shape}, the manifest says {(m['n'], m['dim'])}")
    return ids, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="<derived_root>/features/<run>_<size>")
    setup_logging()
    for folder in ap.parse_args().folders:
        for manifest in sorted(Path(folder).glob("*.json")):
            if not manifest.with_suffix(".csv").exists():
                ids, z = embed(manifest)
                write_csv(manifest.with_suffix(".csv"), [f"{i}.png" for i in ids], z)
                log.info("%s: %s", manifest.with_suffix(".csv"), z.shape)


if __name__ == "__main__":
    main()
