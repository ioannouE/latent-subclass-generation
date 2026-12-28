"""Verify artifacts before reporting held-out ablations."""
import json
import numpy as np
import pandas as pd
from heldout import ROOT, CONFIG, settings, load_config, sha256_file
from summarize import read_run, METRICS

OUT = ROOT / "test_results"
from report import PAIRS as VALIDATION_PAIRS

PAIRS = VALIDATION_PAIRS + [(m, "pooled_concat") for m in ("prototype_only", "tree_only", "conditional")] + [
    ("conditional", "shuffled"), ("pooled_joint", "dino"), ("conditional", "dino"),
    ("conditional", "prototype_only"), ("conditional", "tree_only")]


def verify(task, config):
    cfg, seed, _, recipe, _, old = settings(task)
    label = recipe["labels"]
    prior_table = read_run(task, "test")
    original = pd.read_csv(old/"test/assignments.csv.gz", dtype={"id": str})
    guide = original[original.method == "dino"].set_index("id").sort_index()
    reference = prior_table[prior_table.method.isin(config["references"])]
    tables = [reference]
    widths, replay = {}, []
    for group, methods in config["groups"].items():
        folder = OUT / label / f"s{seed}" / group
        meta = json.loads((folder/"run.json").read_text())
        assert (meta["task"], meta["split"], meta["label"], meta["seed"]) == (task, "test", label, seed)
        assert meta["config"] == sha256_file(CONFIG) and meta["source"] == sha256_file(ROOT/"heldout.py")
        assert meta["blocks"] == sha256_file(ROOT/"ablate.py")
        assert meta["trees"] == sha256_file(old/"trees.npz") and meta["reference"] == sha256_file(old/"test/scores.csv")
        assert meta["scores"] == sha256_file(folder/"scores.csv")
        assert meta["head"] == cfg["head"] and meta["readout"] == cfg["readout"]
        table = pd.read_csv(folder/"scores.csv")
        assert table.method.unique().tolist() == methods and table.seed.eq(seed).all()
        tables.append(table.assign(dataset=label))
        widths.update(meta["widths"])
        for method in methods:
            s = pd.read_csv(folder/f"{method}.csv.gz", dtype={"id": str}).set_index("id").sort_index()
            # Per-image files are split by method and seed. The manifest and
            # hashed scores above identify both. Check assignments against scores.
            assert {"make_id", "fine", "pred", "hit", "ap", "retrieval"} <= set(s)
            assert s.pred.ge(0).all() and s.ap.between(0, 1 + 1e-10).all()
            assert s.index.is_unique and len(s) == meta["queries"]
            assert s[["fine","make_id"]].equals(guide[["fine","make_id"]])
            row = table[table.method == method].set_index("make_id").sort_index()
            np.testing.assert_array_equal(s.groupby("make_id").pred.nunique(), row.occupied)
            np.testing.assert_allclose(s.groupby("make_id").retrieval.mean(), row.retrieval, atol=1e-7)
            np.testing.assert_allclose(s.groupby("make_id")[["hit","ap"]].mean(),
                                       row[["acc","ap"]], atol=1e-7)
            if method == "pooled_joint":
                prior = original[original.method == method].set_index("id").sort_index()
                replay.append(dict(dataset=label, seed=seed, method=method,
                                   match=(prior.pred == s.pred).mean(), ap_error=abs(prior.ap-s.ap).max()))
                np.testing.assert_allclose(prior[["hit","ap"]], s[["hit","ap"]], atol=1e-6)
    assert widths["random_width"] == widths["pooled_joint"] == widths["shuffled"] == widths["conditional"]
    frame = pd.concat(tables)
    assert len(frame) == 13 * guide.make_id.nunique()
    assert frame.seed.eq(seed).all() and frame.method.nunique() == 13
    assert np.isfinite(frame[METRICS]).all().all()
    assert frame.groupby("make_id").k.nunique().eq(1).all()
    assert not frame.duplicated(["make_id","method"]).any()
    assert frame.groupby("method").size().eq(guide.make_id.nunique()).all()
    return frame[["dataset","seed","method","make_id"]+METRICS], replay


def main():
    cfg = load_config(CONFIG)
    tables, checks = zip(*(verify(t, cfg) for t in cfg["tasks"]))
    data = pd.concat(tables)
    keys = ["dataset","method"]
    scores = data.groupby(keys+["seed"])[METRICS].mean()
    mean = scores.groupby(keys).mean()
    for col in ("acc","ap","coverage"):
        mean[col+"_std"] = scores.groupby(keys)[col].std()
    assert scores.groupby(keys).size().eq(3).all()
    checks = pd.DataFrame([x for batch in checks for x in batch])
    assert len(checks) == 12 and len(scores) == 156
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    pairs = []
    for label, frame in data.groupby("dataset"):
        macro = frame.groupby(["method","make_id"])[METRICS].mean()
        n = frame.make_id.nunique()
        index = rng.integers(n, size=(cfg["bootstrap"]["draws"], n))
        for method, ref in PAIRS:
            diff = macro.loc[method]-macro.loc[ref]
            for metric in ["acc","ap","coverage","d01","d12","pr_subclass"]:
                d = diff[metric].to_numpy()
                lo, hi = np.quantile(d[index].mean(1), [.025,.975])
                pairs.append(dict(dataset=label, method=method, reference=ref, metric=metric,
                                  delta=d.mean(), low=lo, high=hi, positive=(d>0).sum(), parents=n))
    paired = pd.DataFrame(pairs)
    data.to_csv(OUT/"classes.csv", index=False)
    scores.to_csv(OUT/"seeds.csv")
    mean.to_csv(OUT/"summary.csv")
    checks.to_csv(OUT/"replay.csv", index=False)
    paired.to_csv(OUT/"paired.csv", index=False)
    report = ["# Phase 3A · held-out ablations", "",
              "Each row averages coarse classes equally, then seeds 0–2. Percentage columns use 0–100. "
              "All methods share Ward counts estimated from training data. The first three rows use the cached "
              "iteration 2 test results. All KSub branches use the pooled a2f encoder. See [protocol](../TEST_PROTOCOL.md).",
              "", f"Across {len(checks)} repeated runs the minimum assignment agreement was "
              f"{checks.match.min():.6f}. Maximum absolute per-image AP difference was {checks.ap_error.max():.3g}.",
              "", "Differences below use percentage points. Intervals resample coarse classes after seed averaging "
              "(10,000 paired draws, 95%, no multiple-comparison adjustment). They do not measure training-seed uncertainty."]
    datasets = ["maskcon_new", "cifar100", "breeds_living17", "breeds_entity30"]
    order = cfg["references"] + sum(cfg["groups"].values(), [])
    for metric, title in [("acc","Hungarian accuracy"), ("ap","Retrieval mAP"), ("coverage","Coverage")]:
        tab = mean[metric].unstack("dataset").loc[order, datasets] * 100
        tab.columns = ["Cars", "CIFAR-100", "Living-17", "Entity-30"]
        tab["Mean"] = tab.mean(axis=1)
        report += ["", f"## {title} (%)", "", tab.reset_index().to_markdown(index=False, floatfmt=".3f")]
    for label in datasets:
        tab = mean.loc[label].loc[order, ["acc","ap","coverage","coarse","recall1","d01","d12","var_ratio","pr_subclass"]].copy()
        tab.iloc[:,:5] *= 100
        tab.columns = ["ACC %","mAP %","Coverage %","Coarse %","R@1 %","D0/D1","D1/D2","Var","Rank"]
        t = paired[(paired.dataset==label) & paired.metric.isin(["acc","ap"])].copy()
        t["estimate"] = [f"{100*r.delta:+.2f} [{100*r.low:+.2f}, {100*r.high:+.2f}]" for r in t.itertuples()]
        view = t.pivot(index=["method","reference"],columns="metric",values="estimate")
        report += ["",f"## {label}","",tab.reset_index().to_markdown(index=False,floatfmt=".3f"),
                   "", "### Method minus reference", "", view.reset_index().to_markdown(index=False)]
    (OUT/"REPORT.md").write_text("\n".join(report)+"\n")
    print(mean[["acc","ap","coverage"]].to_string())


if __name__ == "__main__":
    main()
