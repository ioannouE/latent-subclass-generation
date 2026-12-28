"""Sprint splits and coarse targets for the released BuCSFR transforms."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from lsgen.data.splits import load_split
from lsgen.utils import load_config
from metrics.eval.score import coarse

ROOT = Path(__file__).resolve().parent
CFG = load_config(ROOT / "experiment.yaml")


def rows(data, recipe, split):
    label = recipe["labels"]
    ids = load_split(Path(data["data_root"]) / "splits", split, labels=label)
    y = coarse(data, label, ids).astype(np.int64)
    derived = Path(data["derived_root"])
    if label == "maskcon_new":
        meta = pd.read_parquet(derived / "metadata.parquet", columns=["id", "rel_path"])
        paths = [Path(data["raw_root"]) / p for p in meta.set_index("id").loc[ids].rel_path]
    else:
        paths = [derived / recipe["crop"] / f"{i}.png" for i in ids]
    return np.asarray(ids), y, paths


class Images:
    def __init__(self, paths, y, transform):
        self.paths, self.y, self.transform = paths, y, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index, int(self.y[index])


def transforms(args):
    from datasets.loader_with_fine import build_augmentation, DMixTransform, get_augment
    if args.dataset == "cars196":
        views = [get_augment("cars196", mode, args.img_size) for mode in ("weak", "strong")]
        return DMixTransform(views, [1, 1]), get_augment("cars196", size=args.img_size)
    return build_augmentation(args)


