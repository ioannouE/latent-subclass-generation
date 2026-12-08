"""BREEDS benchmark, data milestone for one subset (docs/DATA_BREEDS.md): hierarchy, centre crops, splits, SSCD duplicate audit, metadata,
report. Run on a GPU node (the `duplicates` stage needs SSCD on a GPU):
    sbatch slurm/prepare_breeds.sh                                            # Living-17
    CONFIG=configs/data_breeds_entity30.yaml sbatch slurm/prepare_breeds.sh   # Entity-30
Only `raw` is BREEDS-specific; splits, duplicates, finalize and report are the CIFAR-100 stages (scripts/prepare_cifar100.py), unchanged.
"""
import argparse
import io
import logging
import re
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

import prepare_cifar100 as base
from lsgen.data.breeds import build_hierarchy, center_crop, load_info, read_shard
from lsgen.data.crops import png_bytes
from lsgen.utils import load_config, manifest_hash, provenance, setup_logging, sha256_bytes, sha256_file, write_json

log = logging.getLogger("prepare_breeds")
SHARDS = {"train": "train", "test": "validation"}  # official_split -> mirror file prefix; ImageNet val is our test


def recheck(P, idx, crop):
    """Re-crops the sampled images from their shards; ids whose PNG is not byte-identical or not pixel-identical to the crop."""
    bad = []
    for shard, g in idx.groupby("shard"):
        imgs = pq.read_table(P.raw / "data" / shard, columns=["image"]).column("image").take(pa.array(g.row.to_numpy())).to_pylist()
        for r, im in zip(g.itertuples(), imgs):
            c = center_crop(Image.open(io.BytesIO(im["bytes"])), **crop)
            if sha256_bytes(png_bytes(c)) != r.png_sha256 or not np.array_equal(np.asarray(Image.open(P.images / f"{r.id}.png")), np.asarray(c)):
                bad.append(r.id)
    return bad


def stage_raw(cfg, P):
    """hierarchy.csv from the official BREEDS files; then, over every shard of the mirror, the images of the subset's classes, centre-cropped
    and written as lossless PNGs; raw manifest (shard sha256s), raw_index.parquet, and a re-crop check on a random subset."""
    classes, _, _ = load_info(cfg["info_dir"])
    mirror = re.findall(r'"(n\d{8})"', (P.raw / "classes.py").read_text())
    if mirror != [w for _, w, _ in classes]:
        raise ValueError("label order of the mirror (classes.py) differs from BREEDS' dataset_class_info.json")
    h = build_hierarchy(cfg["info_dir"], cfg["subset"])
    P.data.mkdir(parents=True, exist_ok=True)
    h.to_csv(P.hierarchy, index=False)
    wnid_of = dict(zip(h.imagenet_label.tolist(), h.wnid))

    P.images.mkdir(parents=True, exist_ok=True)
    files, rows = {}, []
    work = partial(read_shard, wnid_of=wnid_of, out_dir=P.images, **cfg["crop"])
    with Pool(cfg["num_workers"]) as pool:
        for split, prefix in SHARDS.items():
            shards = sorted((P.raw / "data").glob(f"{prefix}-*.parquet"))
            if len(shards) != cfg["n_shards"][split]:
                raise ValueError(f"{split}: {len(shards)} shards, expected {cfg['n_shards'][split]}")
            for k, (sha, r) in enumerate(pool.imap(work, shards)):
                files[f"data/{shards[k].name}"] = sha
                rows += [{**x, "official_split": split, "shard": shards[k].name} for x in r]
                log.info("%s shard %d/%d: %d images", split, k + 1, len(shards), len(r))
    files.update({f"breeds/{f}": sha256_file(f"{cfg['info_dir']}/{f}") for f in ("dataset_class_info.json", "class_hierarchy.txt", "node_names.txt")})
    idx = pd.DataFrame(rows).sort_values("id", ignore_index=True)
    lab = h.set_index("imagenet_label")
    idx["class_id"], idx["make_id"] = lab.class_id.loc[idx.imagenet_label].to_numpy(), lab.make_id.loc[idx.imagenet_label].to_numpy()
    n = idx.groupby(["official_split", "class_id"]).size().unstack(0)
    if idx.id.duplicated().any() or n.isna().any().any() or (n["test"] != 50).any():
        raise ValueError(f"duplicate ids, missing classes or test classes without 50 images: {n.describe()}")
    mh = manifest_hash(files)
    write_json(P.raw_manifest, {**provenance(cfg, dataset_manifest_hash=mh), "manifest_hash": mh, "raw_root": str(P.raw), "files": files})

    sub = idx.iloc[np.random.default_rng(cfg["seed"]).choice(len(idx), cfg["determinism_check_n"], replace=False)]
    bad = recheck(P, sub, cfg["crop"])
    if bad:
        raise RuntimeError(f"PNGs not deterministic or not lossless: {bad[:10]}")
    write_json(P.derived / "png_shas.json", {f"{P.images.name}/{r.id}.png": r.png_sha256 for r in idx.itertuples()})
    idx.to_parquet(P.raw_index, index=False)
    log.info("raw: %d images %s, %d superclasses x %d classes, train images per class %d-%d; %d re-cropped identically; manifest hash %s",
             len(idx), idx.official_split.value_counts().to_dict(), h.make_id.nunique(), h.K_c.iloc[0], n["train"].min(), n["train"].max(),
             len(sub), mh[:16])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_breeds_living17.yaml")
    ap.add_argument("--stages", nargs="+", default=list(base.STAGES), choices=base.STAGES)
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    P = base.Paths(cfg)
    for s in base.STAGES:
        if s in args.stages:
            log.info("=== stage %s", s)
            (stage_raw if s == "raw" else getattr(base, f"stage_{s}"))(cfg, P)


if __name__ == "__main__":
    main()
