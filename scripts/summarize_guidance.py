"""Summary of the DiT guidance sweep (CPU, seconds): val scores of every rung at every guidance scale w, mean and standard deviation over seeds,
from <reports_root>/generation[_<labels>]/<name>_s<seed>_step*_ddim*_w<w>_A/ (slurm/guidance_dit.sh). Rungs not scored yet are skipped.
    python scripts/summarize_guidance.py --configs configs/gen_dit_guidance_*_maskcon_new.yaml
Output: <reports_root>/generation[_<labels>]/dit_guidance.{csv,md,png}. Everything is scored against val; test is not used.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from lsgen.data.labels import suffix
from lsgen.eval.report import exclusion_note, generation_row
from lsgen.utils import REPO_ROOT, load_config, provenance

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = ["CAS subclass", "G3 TV", "G6 purity", "E1 fine acc (generated)", "G1 FID", "G1 recall", "G5 excess KID", "G7 copies", "G2 make acc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    cfgs = [load_config(c) for c in ap.parse_args().configs]
    dcfg = load_config(REPO_ROOT / cfgs[0]["data_config"])
    reports = Path(dcfg["reports_root"]) / f"generation{suffix(cfgs[0]['labels'], dcfg)}"
    rows = [generation_row(d) | {"rung": c["dit"]["name"]} for c in cfgs for d in sorted(reports.glob(f"{c['dit']['name']}_s*_w*_A"))]
    df = pd.DataFrame(rows)
    metrics = [m for m in METRICS if m in df]
    df[["rung", "seed", "guidance"] + metrics].sort_values(["rung", "guidance", "seed"]).to_csv(reports / "dit_guidance.csv", index=False)
    agg = df.groupby(["rung", "guidance"])[metrics].agg(["mean", "std"])
    table = pd.DataFrame({m: [f"{a:.4g} ± {b:.2g}" if pd.notna(a) else "" for a, b in agg[m].to_numpy()] for m in metrics}, index=agg.index)
    table.insert(0, "seeds", df.groupby(["rung", "guidance"]).size())

    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.2))
    for ax, m in zip(axes, metrics):
        for rung, a in agg[m].groupby(level="rung"):
            if a["mean"].notna().any():
                w = a.index.get_level_values("guidance")
                ax.errorbar(w, a["mean"], yerr=a["std"], marker="o", capsize=2, label=rung.removeprefix("dit_"))
        ax.set(title=m, xlabel="guidance w")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(reports / "dit_guidance.png", dpi=120)

    p = provenance(cfgs[0], cfgs[0]["seed"])
    ex = exclusion_note(Path(dcfg["data_root"]) / "splits", labels=cfgs[0]["labels"])
    md = ["# DiT guidance sweep (val)\n", f"Provenance: git `{p['git_hash']}`, configs {', '.join('`' + c['_config_path'] + '`' for c in cfgs)}. "
          f"{ex['note'].capitalize()}: {ex['excluded_conflicting_images']} (train / val / test). Scored on val; test is not used.\n",
          "## Mean ± standard deviation over seeds\n", table.reset_index().to_markdown(index=False), "\n![](dit_guidance.png)\n"]
    (reports / "dit_guidance.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
