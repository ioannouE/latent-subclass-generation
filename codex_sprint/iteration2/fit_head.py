"""Iteration 2 a2f. Reuse the repository train loop with Ward counts."""
import os
import sys

import numpy as np
import torch

from common import settings, inputs, record
from lsgen.methods.repr.ksub.model import oversplit_k
from lsgen.utils import setup_logging, sha256_file
from train_ksub import train


def run(task):
    setup_logging()
    _, seed, _, recipe, data, out = settings(task)
    if not torch.cuda.is_available():
        raise RuntimeError("Submit train.sh to a GPU partition")
    ids, x, y = inputs(data, recipe, "train")
    with np.load(out / "trees.npz") as tree:
        assert np.array_equal(tree["ids"], ids) and np.array_equal(tree["y"], y)
        counts = torch.from_numpy(tree["counts"]).long()
    coarse = torch.from_numpy(y)
    weights = recipe["methods"]["a2f"]
    training_k = oversplit_k(counts, weights["k_over"], torch.bincount(coarse))
    print(recipe["labels"], seed, "readout", counts.tolist(), "train", training_k.tolist())
    net, mu, loss, _ = train(recipe, weights, seed, torch.from_numpy(x), coarse, training_k, torch.device("cuda"))
    if not np.isfinite(loss):
        raise RuntimeError("Nonfinite final loss")
    tree_hash = sha256_file(out / "trees.npz")
    checkpoint = dict(head=net.cpu().state_dict(), training_prototypes=mu.cpu(), k_train=training_k,
                      k_c=counts, seed=seed, labels=recipe["labels"], trees_sha256=tree_hash)
    torch.save(checkpoint, out / "head.tmp")
    os.replace(out / "head.tmp", out / "head.pt")
    record(task, "train", epochs=recipe["epochs"], train_loss=float(loss), samples=len(ids),
           k_train=training_k.tolist(), counts=counts.tolist(), trees_sha256=tree_hash,
           head_sha256=sha256_file(out / "head.pt"), device=torch.cuda.get_device_name())


if __name__ == "__main__":
    run(int(sys.argv[1]))
