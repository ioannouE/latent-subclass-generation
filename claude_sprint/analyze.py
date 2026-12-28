"""Tables of step 3 (claude_sprint/SPEC.md) from results/train/<dataset>/{s*,references_s*}: every arm under both readouts, paired against a reference
value (arm:readout) or against the best reference x readout. Seeds averaged per image first. Runs on the login node in seconds:
    python claude_sprint/analyze.py --dataset cars [--against agree:diff]
"""
import argparse

import pandas as pd

from common import SPRINT, macro, paired_bootstrap

REFS = ("dino", "ksub_a2f", "exemplar")
GEOMETRY = ["cover_km", "cover_diff", "var_ratio", "pr_subclass", "d01", "spread", "knn_coarse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", nargs="+", default=["train"], help="folders under results/; references are always read from train")
    ap.add_argument("--against", help="arm:readout; default: the best reference x readout")
    args = ap.parse_args()
    root, out = SPRINT / "results", SPRINT / "results" / args.results[-1] / args.dataset
    files = lambda t: sorted((root / "train" / args.dataset).glob(f"references_s*/{t}.csv")) + [p for r in args.results for p in sorted((root / r / args.dataset).glob(f"s*/{t}.csv"))]  # noqa: E731
    images, classes = (pd.concat([pd.read_csv(p) for p in files(t)]) for t in ("images", "classes"))
    seeds = images.groupby("arm").seed.nunique()
    per_seed = images.groupby(["arm", "seed", "coarse"])[["acc_km", "acc_diff"]].mean().groupby(["arm", "seed"]).mean()
    mean = images.groupby(["arm", "coarse", "image"], sort=False)[["map", "p5", "acc_km", "acc_diff"]].mean().reset_index()
    arms = {a: t.sort_values(["coarse", "image"]).reset_index(drop=True) for a, t in mean.groupby("arm", sort=False)}
    best = max(((a, r) for a in REFS if a in arms for r in ("km", "diff")), key=lambda t: macro(arms[t[0]], [f"acc_{t[1]}"]).iloc[0])
    arm, readout = args.against.split(":") if args.against else best
    ref, map_ref = arms[arm], max((arms[a] for a in REFS if a in arms), key=lambda t: macro(t, ["map"]).iloc[0]) if not args.against else arms[arm]
    print(f"{args.dataset}: against {arm}:{readout} (ACC {macro(ref, [f'acc_{readout}']).iloc[0]:.4f}); mAP against {'the best reference' if not args.against else arm}")
    ci = lambda a, b: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired_bootstrap(a, b, ref.coarse.to_numpy()))  # noqa: E731
    rows = []
    for a, t in arms.items():
        m, s = macro(t, ["map", "p5", "acc_km", "acc_diff"]), per_seed.loc[a].std()
        rows.append({"arm": a, "seeds": seeds[a], "map": m["map"], "d_map": ci(t["map"], map_ref["map"]), "p5": m.p5,
                     **{k: v for r in ("km", "diff") for k, v in ((f"acc_{r}", f"{m[f'acc_{r}']:.3f}±{s[f'acc_{r}']:.3f}"), (f"d_{r}", ci(t[f"acc_{r}"], ref[f"acc_{readout}"])))}})
    table = pd.DataFrame(rows).round(4)
    geo = classes.groupby(["arm", "seed"])[GEOMETRY].mean().groupby("arm", sort=False).mean().round(3).reset_index()
    if not args.against:
        table.to_csv(out / "summary.csv", index=False)
        geo.to_csv(out / "geometry.csv", index=False)
    print(table.to_string(index=False), "\n", geo.to_string(index=False), sep="")


if __name__ == "__main__":
    main()
