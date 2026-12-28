"""Paired validation comparisons. Only reads outputs, no training or selection."""
from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2] / "results"
KEY = ["experiment", "method", "readout"]
METRICS = ["acc", "coverage", "ari", "recall1", "coarse", "ap", "retrieval",
           "d01", "d12", "pr_subclass", "loo_match"]
EXPERIMENTS = ["baselines", "matched", "context", "resample", "distill", "ablation", "joint"]


def leave_one_out(y, p):
    """Match after removing the query. A tie counts only if the held-out cell has support."""
    y = np.unique(y, return_inverse=True)[1]
    p = np.unique(p, return_inverse=True)[1]
    table = np.zeros((y.max()+1, p.max()+1), int)
    np.add.at(table, (y, p), 1)
    hits = 0
    for i, j in zip(*np.where(table >= 2)):
        table[i, j] -= 1
        rows, cols = linear_sum_assignment(-table)
        table[i, j] += 1
        if np.any((rows == i) & (cols == j)):
            hits += table[i, j]
    return hits / len(y)


def read(experiment, labels):
    path = ROOT / experiment / labels
    df = pd.read_csv(path / "scores.csv").assign(experiment=experiment)
    if experiment == "baselines":
        return df.assign(readout="pooled_kmeans")
    sample = pd.read_csv(path / "assignments.csv.gz", dtype={"id": str})
    keys = ["method", "readout", "make_id", "seed"]
    extras = []
    for key, group in sample.groupby(keys):
        extras.append(dict(zip(keys, key), ap=group.ap.mean(), retrieval=group.retrieval.mean(),
                           loo_match=leave_one_out(group.fine, group.pred)))
    stability = []
    for key, g in sample.groupby(keys[:-1]):
        p = g.pivot(index="id", columns="seed", values="pred")
        assert not p.isna().any().any()
        aris = [adjusted_rand_score(p[i], p[j]) for i, j in itertools.combinations(p.columns, 2)]
        hits = g.groupby("fine").hit.mean()
        stability.append(dict(zip(keys[:-1], key), failures=(hits < .5).sum(),
                              stability=np.mean(aris) if aris else np.nan))
    return df.merge(pd.DataFrame(extras), on=keys, validate="1:1").merge(
        pd.DataFrame(stability), on=keys[:-1], validate="m:1")


def comparisons(per_class):
    rng = np.random.default_rng(42)
    pairs = []
    for key, g in per_class.groupby(KEY):
        experiment, method, readout = key
        if experiment == "baselines":
            continue
        control = "resample" if experiment == "resample" else "matched"
        for other in ["dino", "ksub", "concat"]:
            b = per_class[(per_class.experiment == control) & (per_class.method == other)
                          & (per_class.readout == readout)]
            if b.empty or method == other:
                continue
            delta = g.set_index("make_id")[METRICS] - b.set_index("make_id")[METRICS]
            # Coarse classes are paired and seeds averaged first. This is a sensitivity
            # analysis across classes, not an image bootstrap or a test of generalization.
            arr = delta.to_numpy()
            draws = rng.integers(len(arr), size=(10000, len(arr)))
            lo, hi = np.quantile(arr[draws].mean(1), [.025, .975], axis=0)
            for name, lower, upper in zip(METRICS, lo, hi):
                pairs.append(dict(zip(KEY, key), baseline=other, metric=name,
                                  delta=delta[name].mean(), low=lower, high=upper,
                                  positive=(delta[name] > 0).sum()))
    return pd.DataFrame(pairs)


def count_checks(labels, out):
    # Existing reports provide the hidden reference counts for evaluation only.
    report = ("kest_pool_maskcon_new_val" if labels == "maskcon_new" else "cifar100/kest_pool_val")
    k = pd.read_csv(ROOT.parents[1] / "reports" / report / "per_class.csv",
                    usecols=["make_id", "K_c"]).drop_duplicates().set_index("make_id").K_c
    for exp in ["robust", "adaptive"]:
        df = pd.read_csv(ROOT / exp / labels / "counts.csv", keep_default_na=False, na_values=[""])
        keys = ["sample", "method"] if exp == "adaptive" else ["sample", "width", "power"]
        df["mae"] = abs(df.k - df.make_id.map(k))
        df["exact"] = df.k == df.make_id.map(k)
        df["abstain"] = df.k.isna() if exp == "adaptive" else df.mass < 3
        cols = ["mae", "exact", "abstain"]
        if exp == "robust":
            df["local_mae"] = abs(df.local_k - df.make_id.map(k))
            cols += ["mass", "local_mae"]
        df.groupby(keys)[cols].mean().to_csv(out / f"{exp}.csv")


def summarize(labels):
    out = ROOT / "summary" / labels
    out.mkdir(exist_ok=True, parents=True)
    full = pd.concat([read(exp, labels) for exp in EXPERIMENTS], ignore_index=True)
    assert not full.duplicated(KEY + ["make_id", "seed"]).any()
    assert np.isfinite(full[["acc", "ari", "pr_subclass", "spread"]]).all().all()
    g = full.groupby(KEY + ["seed"]).mean(numeric_only=True).reset_index()
    g.to_csv(out / "by_seed.csv", index=False)
    mean = g.groupby(KEY).mean(numeric_only=True).drop(columns=["seed", "make_id", "failures"])
    mean["acc_std"] = g.groupby(KEY).acc.std()
    mean["seeds"] = g.groupby(KEY).size()
    p = full.groupby(KEY + ["make_id"]).mean(numeric_only=True).reset_index()
    mean["failures"] = p.groupby(KEY).failures.sum(min_count=1)
    mean.to_csv(out / "summary.csv")
    p.to_csv(out / "per_class.csv", index=False)
    comparisons(p).to_csv(out / "paired.csv", index=False)
    count_checks(labels, out)
    probes = pd.read_csv(ROOT / "probes" / labels / "scores.csv")
    for seed in range(3):
        file = ROOT / "joint" / labels / f"probe_{seed}.csv"
        probes = pd.concat([probes, pd.read_csv(file).assign(method="joint", seed=seed)])
    probes.groupby(["method", "seed"]).probe.mean().unstack().to_csv(out / "probes.csv")
    tail = pd.read_csv(ROOT / "tail" / labels / "scores.csv")
    tail.groupby("method")[["acc", "k_error", "coverage", "ari"]].mean().to_csv(out / "tail.csv")
    expected = {"baselines": 5, "matched": 15, "context": 4, "resample": 4,
                "distill": 10, "ablation": 5, "joint": 2}
    for exp, number in expected.items():
        subset = mean.loc[exp]
        assert len(subset) == number and (subset.seeds == (10 if exp == "resample" else 3)).all()
    assert len(tail) == 9 * full.make_id.nunique()
    print(labels, mean[["acc", "coverage", "ari", "ap", "seeds"]].round(4))


if __name__ == "__main__":
    for dataset in ["maskcon_new", "cifar100"]:
        summarize(dataset)
