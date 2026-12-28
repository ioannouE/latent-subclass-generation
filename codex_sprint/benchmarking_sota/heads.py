"""Frozen DINOv3-L heads. Both views are generated from training features."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from lsgen.methods.repr.common import EMA
from lsgen.methods.repr.falcon import Falcon, coarse_neighbors
from lsgen.methods.repr.maskcon import MaskCon
from bucsfr import contrast, hierarchy


@torch.no_grad()
def embed(net, x):
    return torch.cat([F.normalize(net(b)) for b in x.split(2048)])


def grafit(q, k, predictor, bank, y, idx, temperature):
    scores = q @ bank.T / temperature
    scores.scatter_(1, idx[:, None], -torch.inf)
    same = y[idx, None] == y[None]
    nca = scores.logsumexp(1) - scores.masked_fill(~same, -torch.inf).logsumexp(1)
    return nca.mean() - F.cosine_similarity(predictor(q), k).mean()


def train(method, x, y, total, seed, cfg, out, device="cuda"):
    torch.manual_seed(seed)
    params = cfg[method]
    dim, width, batch = cfg["dim"], cfg["hidden"], cfg["batch"]
    nc = int(y.max()) + 1
    net = nn.Sequential(nn.Linear(x.shape[1], width), nn.LayerNorm(width), nn.GELU(),
                        nn.Linear(width, dim)).to(device)
    model = nn.ModuleDict(dict(encoder=net))
    history, proto = [], None
    if method == "falcon":
        pool, take = cfg["neighbors"]
        neighbors = torch.as_tensor(coarse_neighbors(x, y, min(pool, np.bincount(y).min()-1)), device=device)
        model["classifier"] = nn.Linear(dim, total).to(device)
        objective = Falcon(nn.Sequential(net, model["classifier"]), total, nc, device, **params)
    elif method == "maskcon":
        objective = MaskCon(net, dim, device=device, **params)
    elif method == "bucsfr":
        model["classifier"] = nn.Linear(dim, nc).to(device)
        ema = EMA(net, params["momentum"])
        sizes = [params["initial"]] * nc
        bank = F.normalize(torch.randn(params["queue"], dim, device=device))
        parents = torch.full((len(bank),), -1, device=device)
        ptr = 0
    elif method == "grafit":
        ema = EMA(net, params["momentum"])
        model["predictor"] = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, dim)).to(device)
    else:
        raise ValueError(method)
    y, data = torch.as_tensor(y, device=device), torch.as_tensor(x, device=device)
    if method == "grafit":
        bank = embed(net, data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and method in ("falcon", "maskcon"))
    for epoch in range(1, cfg["epochs"]+1):
        if method in ("falcon", "maskcon"):
            objective.start_epoch(epoch)
        if method == "bucsfr" and epoch > params["warmup"] and (epoch-params["warmup"]-1) % params["refresh"] == 0:
            z = embed(ema.net, data).cpu().numpy()
            ids, mu, sizes = hierarchy(z, y.cpu().numpy(), sizes, params["threshold"], seed+epoch)
            history.append(sizes)
            proto = torch.as_tensor(mu, device=device), torch.as_tensor(ids, device=device)
            print("hierarchy", epoch, sizes)
        losses = []
        order = torch.randperm(len(x), device=device)
        for step, idx in enumerate(order[:len(x)//batch*batch].split(batch), 1):
            optimizer.zero_grad(set_to_none=True)
            a, b = [F.normalize(F.dropout(data[idx], p)) for p in cfg["dropout"]]
            parent = y[idx]
            if method == "falcon":
                nn_ids = neighbors[idx]
                cols = torch.rand(nn_ids.shape, device=device).argsort(1)[:, :take]
                loss = objective.loss((a, b, data[nn_ids.gather(1, cols)], parent))
            elif method == "maskcon":
                loss = objective.loss((a, b, parent))
            else:
                ema.update()
                raw = net(a)
                q, k = F.normalize(raw), F.normalize(ema.net(b))
                if method == "grafit":
                    loss = grafit(q, k, model["predictor"], bank, y, idx, params["temperature"])
                else:
                    targets = None if proto is None else (proto[0], proto[1][idx])
                    con = contrast(q, k, bank, parent[:, None] == parents, targets, params["temperature"])
                    loss = .5 * (con + F.cross_entropy(model["classifier"](raw), parent))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
            if method == "grafit":
                bank[idx] = F.normalize(torch.lerp(q.detach(), bank[idx], params["memory_decay"]))
            elif method == "bucsfr":
                bank[ptr:ptr+batch], parents[ptr:ptr+batch] = k, parent
                ptr = (ptr + batch) % len(bank)
            else:
                objective.end_step(step)
        value = torch.stack(losses).mean().item()
        if not np.isfinite(value):
            raise ValueError(f"{method} nonfinite loss at epoch {epoch}")
        scheduler.step()
        print(method, epoch, value)
    state = dict(model=model.state_dict(), history=history)
    if method == "falcon":
        state["mapping"] = objective.m
    if method == "bucsfr":
        state.update(centers=proto[0], assignment=proto[1], teacher=ema.net.state_dict())
    torch.save(state, out / "head.pt")
    return model, state


@torch.no_grad()
def predict(method, model, state, x, q, parent):
    net = model["encoder"]
    device = next(net.parameters()).device
    train, query = [torch.as_tensor(z, device=device) for z in (x, q)]
    pair = tuple(embed(net, z).cpu().numpy() for z in (train, query))
    if method == "falcon":
        m = state["mapping"]
        logits = torch.cat([model["classifier"](net(b)) for b in query.split(2048)])
        pred = logits.masked_fill(m.T[torch.as_tensor(parent, device=device)] == 0, -torch.inf).argmax(1)
        return pair, (pred.cpu().numpy(), m.sum(0).int().tolist())
    if method == "bucsfr":
        sizes = state["history"][-1]
        net.load_state_dict(state["teacher"])
        z = embed(net, query).cpu().numpy()
        pred = np.empty(len(q), int)
        for c, centers in enumerate(state["centers"].split(sizes)):
            pred[parent == c] = (z[parent == c] @ centers.cpu().numpy().T).argmax(1)
        return pair, (pred, sizes)
    return pair, None
