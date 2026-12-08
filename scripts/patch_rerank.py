"""Part-correspondence re-ranking gate (docs/EXPERIMENT_PATCHMATCH.md). Within each coarse class, each image's K nearest frozen-DINO
neighbours (CLS cosine) are re-scored by patch matches with and without the layout check, and the rankings are scored with the fine labels:
(1) what DINO's errors are, (2) p@5 / AUROC of the re-ranking, (3) diffusion-map clustering on the re-ranked neighbour graph.
Needs a GPU (patch tokens and matching):
    sbatch slurm/patch_rerank.sh
Patch tokens are cached in <derived_root>/patch_tokens/<encoder>_<input_size>_<split><tag>/; pair scores next to the report in
<derived_root>/patch_rerank/<report_dir>/. Output: <reports_root>/<report_dir>/{errors, rerank, clustering}.csv + summary.json.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.eval.report import write_results
from lsgen.eval.representation import l2norm
from lsgen.eval.rerank import borda, graph_clustering, neighbour_errors, relation, rerank_metrics
from lsgen.eval.stats import bootstrap, point_table
from lsgen.features.encoders import Embedder
from lsgen.features.extract import Images, read_csv
from lsgen.features.nuisance import flip_proxies
from lsgen.methods.patchmatch import box_mask, grid_positions, pair_scores
from lsgen.utils import REPO_ROOT, load_config, setup_logging, write_json

log = logging.getLogger("patch_rerank")


def subsample(ids, coarse, n_max, seed):
    """At most n_max images per coarse class (seeded), in the original order; n_max None keeps all."""
    if n_max is None:
        return ids
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(coarse == c))[:n_max] for c in np.unique(coarse)])
    return [ids[i] for i in np.sort(keep)]


def car_boxes(derived, ids):
    """(n, 4) the car's bbox in [0, 1] coordinates of its square bbox15 crop (devkit boxes are 1-indexed, inclusive)."""
    m = pd.read_parquet(derived / "metadata.parquet").set_index("id").loc[ids]
    x0, y0 = (m.bbox_x1 - 1 - m.crop_x0) / m.side, (m.bbox_y1 - 1 - m.crop_y0) / m.side
    return np.stack([x0, y0, (m.bbox_x2 - m.crop_x0) / m.side, (m.bbox_y2 - m.crop_y0) / m.side], 1)


@torch.no_grad()
def patch_tokens(cfg, derived, ids, device):
    """(n, P, D) float16 L2-normalised patch tokens (registers and CLS dropped), cached as .npy with the image ids."""
    out = derived / "patch_tokens" / f"{cfg['encoder']}_{cfg['input_size']}_{cfg['split']}{cfg.get('cache_tag', '')}"
    if (out / "ids.json").exists() and json.loads((out / "ids.json").read_text()) == ids:
        return np.load(out / "tokens.npy")
    model = Embedder(cfg["encoder"], input_size=cfg["input_size"]).to(device)
    dl = torch.utils.data.DataLoader(Images([derived / f"bbox15_{cfg['crop_size']}" / f"{i}.png" for i in ids], model.transform),
                                     batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    vit = model.model
    tok = torch.cat([torch.nn.functional.normalize(vit.forward_features(x.to(device))[:, vit.num_prefix_tokens:].float(), dim=2).half().cpu()
                     for x in dl]).numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens.npy", tok)
    write_json(out / "ids.json", ids)
    log.info("patch tokens %s -> %s", tok.shape, out)
    return tok


@torch.no_grad()
def match_all(tok, masks, cand, cfg, device):
    """{score: (n, K)} match / verified / n_mutual / n_inliers of every anchor against its candidates."""
    g = int(round(np.sqrt(tok.shape[1])))
    pos = torch.as_tensor(grid_positions(g), dtype=torch.complex64, device=device)
    tok, masks = torch.as_tensor(tok, device=device), torch.as_tensor(masks, device=device)
    gen = torch.Generator(device).manual_seed(cfg["seed"])
    out = {k: np.zeros(cand.shape, np.float32) for k in ("match", "verified", "n_mutual", "n_inliers")}
    t0 = time.time()
    for i in range(len(cand)):
        c = torch.as_tensor(cand[i], device=device)
        s = pair_scores(tok[i], tok[c], masks[i], masks[c], pos, generator=gen, **cfg["ransac"])
        for k, v in s.items():
            out[k][i] = v.cpu().numpy()
        if i % 1000 == 0:
            log.info("matched %d / %d anchors (%.0f s)", i, len(cand), time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/patch_rerank_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("patch tokens and matching need a GPU: sbatch slurm/patch_rerank.sh")
    device = torch.device("cuda")
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    lab = load_labels(derived, dcfg["data_root"], cfg["labels"])
    ids = load_split(splits_dir, cfg["split"], labels=cfg["labels"])
    ids = subsample(ids, lab.make_id.loc[ids].to_numpy(), cfg.get("max_per_class"), cfg["seed"])
    lab = lab.loc[ids]
    hier = pd.read_csv(Path(dcfg["data_root"]) / "hierarchy.csv").set_index("class_id")  # fine_id = official class under maskcon_new
    coarse, fine = lab.make_id.to_numpy(), lab.fine_id.to_numpy()
    model, make = hier.make_model.loc[fine].to_numpy(), hier.make.loc[fine].to_numpy()

    def embeddings(name):
        files, x = read_csv(derived / "features" / name / f"{cfg['split']}.csv")
        return l2norm(pd.DataFrame(x, index=[f[:-4] for f in files]).loc[ids].to_numpy())

    cls, cls_flip = embeddings(f"{cfg['encoder']}_{cfg['crop_size']}"), embeddings(f"{cfg['encoder']}_{cfg['crop_size']}_flip")
    n, K = len(ids), cfg["k_candidates"]
    cand, cos = np.zeros((n, K), int), np.zeros((n, K), np.float32)
    facing, n_same, n_same_cross = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
    groups = {c: np.flatnonzero(coarse == c) for c in np.unique(coarse)}
    for c, idx in groups.items():
        sim = cls[idx] @ cls[idx].T
        np.fill_diagonal(sim, -np.inf)
        top = np.argsort(-sim, 1, kind="stable")[:, :K]
        cand[idx], cos[idx] = idx[top], np.take_along_axis(sim, top, 1)
        facing[idx] = flip_proxies(cls[idx], cls_flip[idx])[:, 1] > 0  # view proxy: which way the car faces (docs/EXPERIMENT_NHP.md)
        same = fine[idx][:, None] == fine[idx][None]
        np.fill_diagonal(same, False)
        n_same[idx], n_same_cross[idx] = same.sum(1), (same & (facing[idx][:, None] != facing[idx][None])).sum(1)
    log.info("%d %s images after excluding conflicting ones, %d coarse classes, %d candidates each", n, cfg["split"], len(groups), K)

    tok = patch_tokens(cfg, derived, ids, device)
    g = int(round(np.sqrt(tok.shape[1])))
    masks = np.stack([box_mask(b, g) for b in car_boxes(derived, ids)])
    log.info("car patches per image: median %d of %d", np.median(masks.sum(1)), masks.shape[1])
    s = match_all(tok, masks, cand, cfg, device)
    score_dir = derived / "patch_rerank" / cfg["report_dir"]
    score_dir.mkdir(parents=True, exist_ok=True)
    np.savez(score_dir / "scores.npz", ids=np.array(ids), cand=cand, cos=cos, **s)

    rel = relation(fine, model, make, np.arange(n), cand)
    same_view = facing[:, None] == facing[cand]
    scores = {"dino": cos, "match": s["match"], "verified": s["verified"],
              "fused_match": borda(cos, s["match"]), "fused_verified": borda(cos, s["verified"])}
    errors = bootstrap(lambda i: neighbour_errors(rel[i], same_view[i], n_same[i], n_same_cross[i], cfg["top_n"]), groups,
                       cfg["n_boot"], cfg["seed"], cfg["n_jobs"])

    def rerank(i):
        m = rerank_metrics({k: v[i] for k, v in scores.items()}, rel[i], same_view[i], cfg["top_n"])
        p = f"p{cfg['top_n']}"
        return m | {f"gain_{p}": m[f"{p}_fused_verified"] - m[f"{p}_dino"], f"gain_{p}_layout": m[f"{p}_fused_verified"] - m[f"{p}_fused_match"],
                    "mean_n_mutual": float(s["n_mutual"][i].mean()), "mean_n_inliers": float(s["n_inliers"][i].mean())}

    rr = bootstrap(rerank, groups, cfg["n_boot"], cfg["seed"], cfg["n_jobs"])
    dist = np.sqrt(np.maximum(2 - 2 * cos, 0))

    def clustering(idx):
        local = np.searchsorted(idx, cand[idx])  # candidates are in the same class, idx is sorted
        res = {name: graph_clustering(dist[idx], scores[name][idx], local, fine[idx], cfg["n_graph"], cfg["cluster_seeds"])
               for name in ("dino", "fused_match", "fused_verified")}
        out = {f"{m}_{name}": v for name, r in res.items() for m, v in r.items()}
        return out | {"gain_acc": out["acc_fused_verified"] - out["acc_dino"]}

    cl = point_table(clustering, groups)

    def macro(t, m):
        return t[(t.group == "macro") & (t.metric == m)].iloc[0]

    p = f"p{cfg['top_n']}"
    d = cfg["decision"]
    gain, layout, cgain = macro(rr, f"gain_{p}"), macro(rr, f"gain_{p}_layout"), macro(cl, "gain_acc")["mean"]
    target = macro(errors, "wrong_other_make_same_view")["mean"]
    verdict = {"diagnostic": ("targets enough errors" if target >= d["min_target_share"] else "too few errors of the targeted kind")
               + f" (wrong_other_make_same_view {target:.3f}, threshold {d['min_target_share']})",
               "rerank": ("go" if gain["mean"] >= d["min_gain_p5"] and gain["lo"] > 0 else "stop")
               + f" (gain {p} {gain['mean']:+.3f} [{gain['lo']:+.3f}, {gain['hi']:+.3f}], rule >= {d['min_gain_p5']} and lo > 0)",
               "layout": ("the layout check adds" if layout["lo"] > 0 else "the layout check adds nothing")
               + f" (verified - match {layout['mean']:+.3f} [{layout['lo']:+.3f}, {layout['hi']:+.3f}])",
               "clustering": ("go" if cgain >= d["min_gain_acc"] else "stop") + f" (ACC oracle K gain {cgain:+.3f}, rule >= {d['min_gain_acc']})"}
    write_results(Path(dcfg["reports_root"]) / cfg["report_dir"], {"errors": errors, "rerank": rr, "clustering": cl}, cfg, cfg["seed"],
                  dataset_hash, splits_dir, n_images=n, decision=d, verdict=verdict)
    for name, t in (("errors", errors), ("rerank", rr), ("clustering", cl)):
        log.info("%s (macro):\n%s", name, t[t.group == "macro"].set_index("metric")[["mean", "lo", "hi"]].round(3).to_string())
    log.info("verdict:\n%s", "\n".join(f"  {k}: {v}" for k, v in verdict.items()))


if __name__ == "__main__":
    main()
