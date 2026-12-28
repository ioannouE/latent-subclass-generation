"""Audit the placement × count grid and aggregate parents before comparing seeds."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiment import ROOT, CFG, metrics
from common import settings, inputs
from inference import assign_saved
from lsgen.data.splits import load_split
from lsgen.utils import sha256_file
from metrics.eval.score import metadata
from pathlib import Path

OUT = ROOT / "results"
KEY = ["dataset", "dim", "split", "count", "placement"]
VALUES = ["acc", "ari", "nmi", "coverage", "macro_recall", "k", "occupied", "k_mae", "exact", "nonpositive"]


def verify(dataset, dim):
    frames, saved, checks = [], [], []
    for s, seed in enumerate(CFG["seeds"]):
        task = s*len(CFG["datasets"]) + CFG["datasets"].index(dataset)
        _, _, _, recipe, data, old = settings(task)
        out = OUT/f"d{dim}"/dataset/f"s{seed}"
        run = json.loads((out/"run.json").read_text())
        for name, file in [("predictions", out/"predictions.npz"), ("scores", out/"scores.csv"),
                           ("estimate", old/"estimate.json"), ("trees", old/"trees.npz")]:
            assert run[name] == sha256_file(file)
        for key in ("counts", "placements", "splits", "entropy", "initialization"):
            assert run["config"][key] == CFG[key]
        table = pd.read_csv(out/"scores.csv")
        assert table.seed.eq(seed).all() and table.dataset.eq(dataset).all() and table.dim.eq(dim).all()
        assert not table.duplicated(KEY+["make_id"]).any()
        with np.load(out/"predictions.npz") as bank:
            ids, parent, pred, counts = (bank[k] for k in ("ids", "parent", "pred", "counts"))
            with np.load(old/"trees.npz") as tree:
                np.testing.assert_array_equal(bank["train"], tree["ids"])
                np.testing.assert_array_equal(bank["train_parent"], tree["y"])
            split = np.repeat(CFG["splits"], bank["splits"])
        if s == 0:
            anchor = ids, parent, split
            fine = metadata(data, dataset, ids.tolist()).fine_id.to_numpy()
        else:
            for a, b in zip(anchor, (ids, parent, split)):
                np.testing.assert_array_equal(a, b)
        saved.append(pred)
        lookup = table.set_index(["split","count","placement","make_id"]).sort_index()
        assert len(table) == len(counts)*len(CFG["splits"])*len(CFG["counts"])*len(CFG["placements"])
        for c, budgets in enumerate(counts):
            with np.load(out/f"tree_{c}.npz") as tree:
                steps = tree["steps"]
            invalid = np.flatnonzero(steps[:, 2] <= 1 / CFG["entropy"][dataset]["threshold"])
            threshold_k = len(steps)+1-invalid[0] if len(invalid) else 1
            assert budgets[CFG["counts"].index("threshold")] == threshold_k
            for i, j in combinations(range(len(budgets)), 2):
                if budgets[i] == budgets[j]:
                    np.testing.assert_array_equal(pred[i][:, parent == c], pred[j][:, parent == c])
        for stage in CFG["splits"]:
            mask = split == stage
            np.testing.assert_array_equal(ids[mask], load_split(Path(data["data_root"])/"splits", stage, labels=dataset))
            for c, budgets in enumerate(counts):
                ix = np.flatnonzero(mask & (parent == c))
                for i, count in enumerate(CFG["counts"]):
                    for j, name in enumerate(CFG["placements"]):
                        row = lookup.loc[(stage, count, name, c)]
                        result = metrics(fine[ix], pred[i, j, ix], budgets[i], budgets[-1])
                        np.testing.assert_allclose(row[list(result)].to_numpy(float), list(result.values()), atol=1e-10)
            if dim == 1024:
                source = old/stage/"assignments.csv.gz"
                if stage == "val" and dataset.startswith("breeds_") and not source.exists():
                    # Iteration 2 saved the train-fitted centers with the test readout.
                    source = old/"test/dino_centers.npz"
                    names, features, coarse = inputs(data, recipe, stage)
                    np.testing.assert_array_equal(names, ids[mask])
                    np.testing.assert_array_equal(coarse, parent[mask])
                    ref = assign_saved(features, coarse, source)
                else:
                    ref = pd.read_csv(source, dtype={"id":str})
                    ref = ref[ref.method == "dino"].set_index("id").loc[ids[mask]].pred.to_numpy()
                replay = pred[CFG["counts"].index("persistent"), CFG["placements"].index("ksub_init"), mask]
                checks.append(dict(dataset=dataset, seed=seed, split=stage, source=str(source.relative_to(old)),
                                   n=len(ref), mismatches=int((ref!=replay).sum())))
        frames.append(table)
    stable = []
    for stage in CFG["splits"]:
        for i, count in enumerate(CFG["counts"]):
            for j, name in enumerate(CFG["placements"]):
                aris = []
                for c in np.unique(parent):
                    ix = np.flatnonzero((split == stage) & (parent == c))
                    aris.extend(adjusted_rand_score(a[i,j,ix], b[i,j,ix]) for a,b in combinations(saved, 2))
                stable.append(dict(dataset=dataset, dim=dim, split=stage, count=count,
                                   placement=name, seed_ari=np.mean(aris)))
    return pd.concat(frames), pd.DataFrame(stable), pd.DataFrame(checks)


def contrasts(rows):
    rng = np.random.default_rng(42)
    for (dataset, dim, stage), frame in rows.groupby(KEY[:3]):
        table = frame.pivot_table(index="make_id", columns=["count","placement"], values="acc")
        draws = rng.integers(len(table), size=(CFG["bootstrap"], len(table)))
        pairs = [(("oracle", m), ("threshold", m)) for m in CFG["placements"]]
        for count in CFG["counts"]:
            pairs += [((count, m), (count, "bucsfr")) for m in CFG["placements"] if m != "bucsfr"]
        pairs += [(("persistent","sprint_search"), ("threshold","bucsfr")),
                  (("pooled","ksub_init"), ("threshold","bucsfr"))]
        for left, right in pairs:
            delta = (table[left]-table[right]).to_numpy()
            low, high = np.quantile(delta[draws].mean(1), [.025, .975])
            yield dict(dataset=dataset, dim=dim, split=stage, left="/".join(left), right="/".join(right),
                       delta=delta.mean(), low=low, high=high)


def report():
    results = [verify(d, dim) for dim in CFG["spaces"] for d in CFG["datasets"]]
    classes, stability, checks = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    seeds = classes.groupby(KEY+["seed"])[VALUES].mean().reset_index()
    group = seeds.groupby(KEY)[VALUES]
    summary = group.mean().join(group.std().add_suffix("_sd")).reset_index().merge(stability, on=KEY, validate="one_to_one")
    differences = pd.DataFrame(contrasts(classes))
    for name, frame in [("classes", classes), ("seeds", seeds), ("summary", summary),
                        ("paired", differences), ("replay", checks)]:
        frame.to_csv(OUT/f"{name}.csv", index=False)
    lines = ["# Frozen DINOv3-L clustering comparison", "",
             "All placements use the same parent-specific training rows and cosine assignment of held-out queries. "
             "Accuracy is Hungarian matched within parent, averaged over parents then seeds. "
             "Each column fixes one count source across rows. The oracle column uses true K. "
             "Threshold uses the first rejected BuCSFR merge. Pooled and persistent use cached KSub and Ward estimates.",
             "", "These are clustering components. No encoder or head is trained. "
             "The official exclusions apply to all splits. See the [protocol](../README.md) for limitations.",
             "", f"KSub initialization at persistent counts differed from archived DINO on {checks.mismatches.sum()} "
             f"of {checks.n.sum()} query assignments by raw label ID. "
             f"For {checks.source.str.endswith('.npz').sum()} BREEDS validation runs without archived assignments, "
             "we reconstructed the reference from saved training centroids. See [replay.csv](replay.csv).", ""]
    for stage in CFG["splits"]:
        for dim in CFG["spaces"]:
            for dataset in CFG["datasets"]:
                part = summary[(summary.split == stage) & (summary.dim == dim) & (summary.dataset == dataset)]
                grid = part.pivot(index="placement", columns="count", values="acc")
                view = grid.loc[CFG["placements"], ["oracle","threshold","pooled","persistent"]]*100
                view["Oracle minus threshold (pp)"] = view.oracle-view.threshold
                counts = part[part.placement == "bucsfr"].set_index("count")
                lines += [f"## {dataset} · {stage} · {dim} dimensions", "", "Accuracy (%)", "",
                          view.to_markdown(floatfmt=".2f"), "", "Counts and average forced merges with nonpositive information", "",
                          counts[["k","k_mae","exact","nonpositive"]].to_markdown(floatfmt=".3f"), ""]
    (OUT/"REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
