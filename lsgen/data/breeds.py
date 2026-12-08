"""BREEDS (Santurkar et al., ICLR 2021) on ImageNet ILSVRC-2012: coarse = BREEDS superclass (`make_id`), hidden subclass = ImageNet class
(`fine_id`). The subclass lists are those of the official benchmarks, robustness.tools.breeds_helpers.make_<subset>(info_dir, split="rand")
with source and target taken together. They are re-implemented here from the official hierarchy files (data/breeds/, copied from
MadryLab/BREEDS-Benchmarks `imagenet_class_hierarchy/modified`), so that no third-party code is run. Images come from the Hugging Face
mirror ILSVRC/imagenet-1k: parquet shards with the original JPEG bytes and the standard 0-999 label."""
import io
import json
from graphlib import TopologicalSorter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from lsgen.data.crops import png_bytes
from lsgen.utils import sha256_bytes

ROOT = "n00001740"  # "entity"
SEED = 2            # random_seed of every make_<subset> in breeds_helpers
SUBSETS = {"living17": {"level": 5, "ancestor": "n00004258", "n_sub": 4},   # make_living17: ancestor "living thing"
           "entity30": {"level": 4, "ancestor": None, "n_sub": 8}}          # make_entity30


def load_info(info_dir):
    """ImageNet classes [(label, wnid, name)] in label order, hierarchy edges [(parent, child)], node names {wnid: name}."""
    info_dir = Path(info_dir)
    classes = [tuple(c) for c in json.loads((info_dir / "dataset_class_info.json").read_text())]
    edges = [tuple(line.split()) for line in (info_dir / "class_hierarchy.txt").read_text().splitlines() if line.strip()]
    names = dict(line.split("\t") for line in (info_dir / "node_names.txt").read_text().splitlines() if line.strip())
    return classes, edges, names


def parent_graph(leaves, edges):
    """{node: set of children}, restricted to the ancestors of the leaves (breeds_helpers' backward BFS from the ImageNet classes)."""
    parents = {}
    for p, c in edges:
        parents.setdefault(c, set()).add(p)
    children, todo = {}, {w for w in leaves if w in parents}
    while todo:
        nxt = set()
        for w in todo:
            for p in parents.get(w, ()):
                children.setdefault(p, set()).add(w)
                nxt.add(p)
        todo = nxt
    return children


def levels(children, root=ROOT):
    """Depth of every node below root, by the LONGEST path from root (as breeds_helpers' level dict)."""
    reach, todo = {root}, [root]
    while todo:
        n = todo.pop()
        for c in children.get(n, ()):
            if c not in reach:
                reach.add(c)
                todo.append(c)
    preds = {n: set() for n in reach}
    for n in reach:
        for c in children.get(n, ()):
            preds[c].add(n)
    depth = {root: 0}
    for n in TopologicalSorter(preds).static_order():
        for c in children.get(n, ()):
            depth[c] = max(depth.get(c, 0), depth[n] + 1)
    return depth


def descendants(children, n):
    out, todo = {n}, [n]
    while todo:
        for c in children.get(todo.pop(), ()):
            if c not in out:
                out.add(c)
                todo.append(c)
    return out


def leaves_under(children, leaf_set, n):
    """ImageNet classes below n (and n itself if it is one); the search does not continue below a class other than n
    (breeds_helpers.leaves_reachable)."""
    out, todo = {n} & leaf_set, [n]
    while todo:
        for c in children.get(todo.pop(), ()):
            if c in leaf_set:
                out.add(c)
            else:
                todo.append(c)
    return out


def breeds_subclasses(classes, edges, level, ancestor, n_sub, seed=SEED, root=ROOT):
    """{superclass wnid: [n_sub subclass wnids]} of the official benchmark (get_superclasses with split="rand"): superclasses = nodes at
    `level` (below `ancestor`) with >= n_sub ImageNet classes, in sorted order; for each, starting from the first descendant with >= 2
    children, n_sub classes drawn without replacement from the sorted pool with one RandomState(seed) shared over superclasses. The first
    n_sub / 2 are BREEDS' source subclasses, the rest its target subclasses."""
    leaf_set = {w for _, w, _ in classes}
    children = parent_graph([w for _, w, _ in classes], edges)
    depth = levels(children, root)
    valid = descendants(children, ancestor) if ancestor is not None else None
    nodes = sorted(v for v, d in depth.items() if d == level and (valid is None or v in valid))
    supers = [n for n in nodes if len(leaves_under(children, leaf_set, n)) >= n_sub]
    rng, out = np.random.RandomState(seed), {}
    for sc in supers:
        desc = sorted(children.get(sc, ()))
        while len(desc) == 1:
            desc = sorted(children.get(desc[0], ()))
        pool = sorted(w for d in desc for w in sorted(leaves_under(children, leaf_set, d)))
        out[sc] = [str(w) for w in rng.choice(pool, n_sub, replace=False)]
    return out


def build_hierarchy(info_dir, subset):
    """One row per subclass with the columns of the Stanford Cars data/hierarchy.csv (so lsgen.data.labels.load_labels reads it unchanged):
    class_id = fine_id = 0..N-1 in ImageNet label order, make_id = superclass index in BREEDS' (sorted) order, `make` = superclass name,
    `make_model` = class name; plus wnid, imagenet_label, superclass_wnid and BREEDS' domain (source / target). Raises unless every
    subclass lies in one superclass and every superclass has n_sub subclasses."""
    classes, edges, names = load_info(info_dir)
    s = SUBSETS[subset]
    sub = breeds_subclasses(classes, edges, s["level"], s["ancestor"], s["n_sub"])
    label = {w: (k, name) for k, w, name in classes}
    rows = [{"wnid": w, "imagenet_label": label[w][0], "class_name": label[w][1], "superclass_wnid": sc, "make_id": i,
             "make": names.get(sc, sc), "domain": "source" if j < s["n_sub"] // 2 else "target"}
            for i, (sc, ws) in enumerate(sub.items()) for j, w in enumerate(ws)]
    h = pd.DataFrame(rows).sort_values("imagenet_label", ignore_index=True)
    if h.wnid.duplicated().any():
        raise ValueError(f"subclasses under two superclasses: {sorted(h.wnid[h.wnid.duplicated()])}")
    h["class_id"] = h["fine_id"] = np.arange(len(h))
    h["make_model"] = h.class_name
    h["K_c"] = h.groupby("make_id").fine_id.transform("size")
    if (h.K_c != s["n_sub"]).any():
        raise ValueError(f"{subset}: K_c {sorted(set(h.K_c))}, expected {s['n_sub']}")
    return h[["class_id", "class_name", "make", "make_model", "make_id", "fine_id", "K_c", "wnid", "imagenet_label", "superclass_wnid", "domain"]]


def center_crop(img, resize=256, size=224):
    """Short side -> resize (bilinear), then the centre size x size square: the standard ImageNet evaluation crop. Metadata (e.g. an
    embedded ICC profile, which PNG encoding would otherwise copy) is dropped: the PNG holds the decoded pixels only."""
    img = img.convert("RGB")
    img.info = {}
    w, h = img.size
    k = resize / min(w, h)
    img = img.resize((max(resize, round(w * k)), max(resize, round(h * k))), Image.BILINEAR)
    w, h = img.size
    x, y = round((w - size) / 2), round((h - size) / 2)
    return img.crop((x, y, x + size, y + size))


def image_id(path, wnid):
    """Image id from the mirror's file name: 'n01440764_10026[_n01440764].JPEG' -> 'n01440764_10026',
    'ILSVRC2012_val_00000001_n01751748.JPEG' -> 'ILSVRC2012_val_00000001'. Raises if the name does not carry the label's wnid."""
    stem = Path(path).stem
    if wnid not in stem:
        raise ValueError(f"{path}: file name does not match label {wnid}")
    return stem.removesuffix("_" + wnid)


def read_shard(path, wnid_of, out_dir, resize, size):
    """One parquet shard: sha256 of the file, and per image of a wanted class (`wnid_of`: ImageNet label -> wnid) its id, row, label,
    sha256 of the cropped pixels and of the PNG written to out_dir/{id}.png."""
    data = Path(path).read_bytes()
    t = pq.read_table(pa.BufferReader(data), columns=["label"])
    lab = t.column("label").to_numpy()
    keep = np.flatnonzero(np.isin(lab, list(wnid_of)))
    rows = []
    if len(keep):
        imgs = pq.read_table(pa.BufferReader(data), columns=["image"]).column("image").take(pa.array(keep)).to_pylist()
        for k, im in zip(keep, imgs):
            i = image_id(im["path"], wnid_of[int(lab[k])])
            crop = center_crop(Image.open(io.BytesIO(im["bytes"])), resize, size)
            b = png_bytes(crop)
            (Path(out_dir) / f"{i}.png").write_bytes(b)
            rows.append({"id": i, "row": int(k), "imagenet_label": int(lab[k]), "pixel_sha256": sha256_bytes(np.asarray(crop).tobytes()),
                         "png_sha256": sha256_bytes(b)})
    return sha256_bytes(data), rows
