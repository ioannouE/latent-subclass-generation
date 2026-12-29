"""Two-GPU image training using the authors' MoCo, augmentations and run_hkmeans."""
from datetime import timedelta
import gc
import math
import os
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.models import resnet50

from common import settings
from protocol import ROOT, CFG, Images, rows
from lsgen.utils import sha256_file, provenance, write_json
from protocol import transforms
from moco.builder import MoCo
from utils.utils import run_hkmeans


def initialized_resnet(pretrained):
    assert pretrained
    net = resnet50(weights=None)
    net.load_state_dict(torch.load(ROOT / CFG["initializer"], map_location="cpu", weights_only=True))
    return net


@torch.no_grad()
def extract(model, loader, key=False):
    model.eval()
    encode = model.extract_mlp if key else model.extract_embedding_q
    return torch.cat([encode(images.cuda(non_blocking=True)) for images, _, _ in loader])


def refresh(model, loader, y, args, rank):
    # The release computes identical full-gallery features per rank. Only rank zero clusters.
    size = torch.zeros(1, device="cuda", dtype=torch.long)
    if rank == 0:
        features = extract(model, loader, key=True)
        labeled = np.column_stack((features.cpu().numpy(), y.astype("f")))
        result = run_hkmeans(labeled, args, args.dim)
        gc.collect()  # free faiss GPU objects before the loader forks: a worker that inherits one aborts when it collects it
        size[0] = len(result["centroids"][0])
    dist.broadcast(size, 0)
    k = size.item()
    if rank:
        result = dict(im2cluster=[torch.empty(len(y), dtype=torch.long, device="cuda")],
                      centroids=[torch.empty(k, args.dim, device="cuda")],
                      density=[torch.empty(k, device="cuda")],
                      cluster_num_perc=[torch.empty(args.category_num, dtype=torch.long, device="cuda")])
    for name in ("im2cluster", "centroids", "density", "cluster_num_perc"):
        dist.broadcast(result[name][0], 0)
    args.cluster_num_perc = result["cluster_num_perc"][0].long().tolist()
    assert sum(args.cluster_num_perc) == k and min(args.cluster_num_perc) >= 1
    assert torch.isfinite(result["centroids"][0]).all()
    return result


def run(task, stage, smoke):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=timedelta(minutes=90))
    assert dist.get_world_size() == 2
    base, seed, _, recipe, data, old = settings(task)
    label = recipe["labels"]
    assert list(CFG["datasets"]) == base["datasets"] and CFG["seeds"] == base["seeds"]
    assert subprocess.check_output(["git", "-C", ROOT/"upstream", "rev-parse", "HEAD"], text=True).strip() == CFG["source"]
    assert sha256_file(ROOT / CFG["initializer"]) == CFG["sha256"]
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.autograd.set_detect_anomaly(False)
    ids, y, paths = rows(data, recipe, "train")
    with np.load(old / "trees.npz") as tree:
        assert np.array_equal(ids, tree["ids"]) and np.array_equal(y, tree["y"])
    nc = len(np.unique(y))
    args = SimpleNamespace(**CFG["datasets"][label], category_num=nc, name_list=list(range(nc)),
                           img_size=CFG["img_size"], aug_plus=CFG["aug_plus"], dim=CFG["dim"])
    if smoke:
        subset = np.concatenate([np.flatnonzero(y == c)[:64] for c in range(nc)])
        paths, y, ids = [paths[i] for i in subset], y[subset], ids[subset]
        args.initial = 4
    args.cluster_num_perc = [args.initial] * nc
    out = ROOT / "runs" / ("smoke" if smoke else label) / f"s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    view, clean = transforms(args)
    train = Images(paths, y, view)
    sampler = DistributedSampler(train)
    batch = CFG["batch"] // 2
    kwargs = dict(num_workers=CFG["workers"]//2, pin_memory=True, persistent_workers=True)
    loader = DataLoader(train, sampler=sampler, batch_size=batch, drop_last=True, **kwargs)
    gallery = DataLoader(Images(paths, y, clean), batch_size=2*batch, **kwargs)
    net = MoCo(initialized_resnet, args, args.dim, CFG["queue"], CFG["ema"], CFG["temperature"]).cuda()
    model = DistributedDataParallel(net, device_ids=[rank])
    optimizer = torch.optim.SGD(model.parameters(), lr=CFG["lr"], momentum=CFG["momentum"],
                                weight_decay=CFG["weight_decay"])
    start = stage * CFG["epochs"] // args.stages
    end = 2 if smoke else (stage + 1) * CFG["epochs"] // args.stages
    state_path = out / "checkpoint.pt"
    history = []
    if not smoke and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        assert state["seed"] == seed and state["label"] == label and start <= state["epoch"] <= end
        start, history = state["epoch"], state["history"]
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if history:
            args.cluster_num_perc = history[-1]
        del state
    elif start:
        raise RuntimeError("Missing previous stage")
    if not rank:
        print(label, seed, start, end, len(y), torch.cuda.get_device_name(), flush=True)
        write_json(out/f"stage{stage}.json", dict(**provenance(CFG, seed), job=os.environ["SLURM_JOB_ID"],
                   label=label, start=start, end=end, smoke=smoke, trees=sha256_file(old/"trees.npz")))
    for epoch in range(start, end):
        sampler.set_epoch(epoch)
        # Reproducible view and Bernoulli streams across stage boundaries.
        torch.manual_seed(seed * 1000 + epoch)
        for group in optimizer.param_groups:
            group["lr"] = CFG["lr"] * .5 * (1 + math.cos(math.pi * epoch / CFG["epochs"]))
        clusters = None
        if epoch >= (1 if smoke else CFG["warmup"]):
            clusters = refresh(net, gallery, y, args, rank)
            history.append(args.cluster_num_perc.copy())
        model.train()
        losses = []
        for i, (views, index, parent) in enumerate(loader):
            q, k = (v.cuda(non_blocking=True) for v in views)
            parent = parent.cuda(non_blocking=True)
            logits, target, coarse, weights = model(q, k, cluster_result=clusters,
                index=index.cuda(non_blocking=True), labels_queue=parent, epoch=epoch)
            if clusters is None:
                contrast = F.cross_entropy(logits, target)
            else:
                # The release catches internal selection errors. Never score a silent fallback.
                assert isinstance(logits, list) and len(logits) == 1 and weights is not None
                contrast = -(weights * logits[0].log_softmax(1)).sum(1).mean()
            loss = .5 * (contrast + F.cross_entropy(coarse, parent))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            if smoke and i == 0:
                break
        mean = torch.stack(losses).mean().item()
        assert math.isfinite(mean)
        if not rank:
            print("epoch", epoch+1, "loss", mean, "counts", args.cluster_num_perc, flush=True)
            if not smoke and ((epoch+1) % 5 == 0 or epoch+1 == end):
                torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), history=history,
                                seed=seed, label=label, epoch=epoch+1), out/"checkpoint.tmp")
                os.replace(out/"checkpoint.tmp", state_path)
        dist.barrier()
    if not rank and (smoke or end == CFG["epochs"]):
        def save(split, loader, names):
            x = extract(net, loader).cpu().numpy()
            assert x.shape == (len(names), 2048) and np.isfinite(x).all()
            np.savez(out/f"{split}.npz", ids=names, x=x)
            print("saved", split, x.shape, flush=True)
        save("train", gallery, ids)
        if not smoke:
            te, parent, files = rows(data, recipe, "test")
            assert not set(te).intersection(ids)
            save("test", DataLoader(Images(files, parent, clean), batch_size=2*batch, **kwargs), te)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), "--smoke" in sys.argv)
