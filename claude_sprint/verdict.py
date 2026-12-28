"""Step 11 of claude_sprint/SPEC.md: gate sign against the measured val mAP difference, and the selected arm against the best reference, with val images and
with whole subclasses resampled. Login node, seconds:  python claude_sprint/verdict.py"""
import numpy as np
import pandas as pd

from common import SPRINT, macro, paired_bootstrap
from lsgen.data.labels import load_labels
from lsgen.data.splits import load_split
from lsgen.utils import load_config


def subclass_ci(d, coarse, fine, n_boot=2000):
    """95% CI of the macro mean of d with the subclasses of each coarse class resampled."""
    t = pd.DataFrame({"d": d, "c": coarse, "f": fine}).dropna().groupby(["c", "f"]).d.agg(["sum", "size"])
    rng, boot = np.random.default_rng(0), []
    for c in t.index.unique("c"):
        s, n = t.loc[c, "sum"].to_numpy(), t.loc[c, "size"].to_numpy()
        i = rng.integers(len(s), size=(n_boot, len(s)))
        boot.append(s[i].sum(1) / n[i].sum(1))
    return np.quantile(np.mean(boot, 0), [.025, .975])


def main():
    cfg = load_config("claude_sprint/configs/breeds.yaml")
    show = lambda t: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*t)  # noqa: E731
    for name, ds in cfg["datasets"].items():
        files = sorted((SPRINT / "results/train" / name).glob("references_s*/images.csv")) + sorted((SPRINT / "results/chain_na" / name).glob("s*/images.csv"))
        if not files:
            print(name, "no results yet")
            continue
        per = pd.concat([pd.read_csv(p) for p in files])
        counts = per.groupby("arm").seed.nunique().to_dict()
        if len(counts) < 5 or min(counts.values()) < 3:
            print(name, "incomplete", counts)
            continue
        dcfg = load_config(ds["data_config"])
        labels = load_labels(dcfg["derived_root"], dcfg["data_root"], ds["labels"]).loc[load_split(f"{dcfg['data_root']}/splits", "val", labels=ds["labels"])]
        fine = labels.assign(image=labels.groupby("make_id").cumcount()).set_index(["make_id", "image"]).fine_id
        cols = ["map", "acc_km", "acc_diff"]
        arms = {a: t.reset_index() for a, t in per.groupby(["arm", "coarse", "image"])[cols].mean().groupby("arm")}
        coarse = arms["dino"].coarse.to_numpy()
        f = fine.loc[list(zip(coarse, arms["dino"].image))].to_numpy()
        print(f"\n== {name}\n" + pd.DataFrame({a: macro(t, cols) for a, t in arms.items()}).T.round(4).to_string())
        score = [pd.read_csv(p).score.mean() for p in sorted((SPRINT / "results/transfer" / name).glob("s*/classes.csv"))]
        cross, dino = arms["chain_cross_na"], arms["chain_dino_na"]
        print("gate score", np.round(score, 4), "| cross - dino: mAP", show(paired_bootstrap(cross["map"], dino["map"], coarse)),
              "ACC km", show(paired_bootstrap(cross.acc_km, dino.acc_km, coarse)))
        best = lambda names: max(((a, r) for a in names for r in cols[1:]), key=lambda t: macro(arms[t[0]], [t[1]]).iloc[0])  # noqa: E731
        ref, pick = best(["dino", "ksub_a2f", "exemplar"]), best(["chain_cross_na" if np.mean(score) > 0 else "chain_dino_na"])
        d = arms[pick[0]][pick[1]] - arms[ref[0]][ref[1]]
        point = paired_bootstrap(d, 0 * d, coarse)
        print(f"selected {pick} against {ref}: images", show(point), "| subclasses [{:+.3f}, {:+.3f}]".format(*subclass_ci(d.to_numpy(), coarse, f)))


if __name__ == "__main__":
    main()
