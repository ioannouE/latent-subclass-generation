"""Gate 2a of the coarse-contrastive spectrum (docs/EXPERIMENT_CSPEC.md): R4 var_ratio of z on val for every gamma, against
gamma = inf (PCA-50 of the frozen class features). z is fitted on train with coarse labels only; fine labels score val. CPU, minutes:
    sbatch slurm/cspec_gate.sh
Output: <reports_root>/<report_dir>/<encoder>_<crop>/{r4.csv (one block per gamma), spectrum.csv (top-m lambda per class), summary.json}.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from eval_representation import load, r4_table
from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.eval.report import write_results
from lsgen.eval.representation import l2norm, r4_metric
from lsgen.methods.cspec import cspec_embed
from lsgen.utils import REPO_ROOT, load_config, setup_logging

log = logging.getLogger("cspec_gate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cspec_gate_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    setup_logging()
    derived, splits_dir = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    dataset_hash = json.loads((splits_dir.parent / "manifests" / "raw_manifest.json").read_text())["manifest_hash"]
    meta = load_labels(derived, dcfg["data_root"], cfg["labels"])[["make_id", "fine_id"]]
    gammas = [float(g) for g in cfg["gammas"]]
    for enc in cfg["encoders"]:
        name = f"{enc}_{cfg['crop_size']}"
        (xtr, mtr), (xva, mva) = (load(derived, name, s, meta, load_split(splits_dir, s, labels=cfg["labels"])) for s in ("train", "val"))
        make, fine = mva.make_id.to_numpy(), mva.fine_id.to_numpy()  # fine: scoring only
        multi = {c: np.flatnonzero(make == c) for c in np.unique(make) if len(np.unique(fine[make == c])) >= 2}
        r4, spec = [], []
        for g in gammas:
            z, lams = cspec_embed(l2norm(xtr), mtr.make_id.to_numpy(), l2norm(xva), make, g, cfg["m"])
            r4.append(r4_table(r4_metric(z, fine), multi, cfg["n_boot"], cfg["seed"], cfg["n_jobs"], cfg["subsample"]).assign(gamma=g))
            spec += [{"gamma": g, "make_id": c, "i": i + 1, "lambda": v} for c, lam in lams.items() for i, v in enumerate(lam)]
        r4 = pd.concat(r4, ignore_index=True)
        vr = r4.query("group == 'macro' and metric == 'var_ratio'").set_index("gamma")["mean"]
        log.info("%s macro var_ratio by gamma: %s; best drop vs gamma=inf %.3f (gate: >= 0.05)", name, vr.round(3).to_dict(),
                 vr[np.inf] - vr.drop(np.inf).min())
        write_results(Path(dcfg["reports_root"]) / cfg["report_dir"] / name, {"r4": r4, "spectrum": pd.DataFrame(spec)}, cfg, cfg["seed"],
                      dataset_hash, splits_dir, encoder=name, split="val", n_train=len(xtr), n_val=len(xva))


if __name__ == "__main__":
    main()
