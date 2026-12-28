"""Check saved Joint query transforms and release input transforms before full training."""
from types import SimpleNamespace
import numpy as np

from common import settings, inputs
from protocol import CFG, Images, rows
from protocol import transforms
from score_bucsfr import joint_query


def check(task):
    _, seed, _, recipe, data, old = settings(task)
    label = recipe["labels"]
    ids, y, paths = rows(data, recipe, "train")
    with np.load(old/"trees.npz") as tree:
        assert np.array_equal(ids, tree["ids"]) and np.array_equal(y, tree["y"])
    if seed == 0:
        args = SimpleNamespace(img_size=CFG["img_size"], aug_plus=True, **CFG["datasets"][label])
        aug, _ = transforms(args)
        images, _, _ = Images(paths, y, aug)[0]
        assert len(images) == 2 and all(im.shape == (3, 224, 224) for im in images)
    te, dino, parent = inputs(data, recipe, "test")
    joint = joint_query(recipe, data, old, seed, te, dino, parent)
    print(label, seed, joint.shape, flush=True)


if __name__ == "__main__":
    for i in range(len(CFG["datasets"])*len(CFG["seeds"])):
        check(i)
