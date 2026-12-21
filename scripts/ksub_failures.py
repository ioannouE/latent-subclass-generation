"""Where the best ksub runs fail on test, against frozen DINOv3-L (diagnostic only, no training, nothing selected). CPU, minutes; reads
the cached embeddings and each run's own cluster assignment (<derived_root>/ksub_clusters/<clusters>_s<seed>.csv):
    CONFIG=configs/ksub_failures_maskcon_new.yaml sbatch slurm/ksub_failures.sh
Output in <reports_root>/<out_dir>/ (every number a mean over seeds unless stated; figures with images use seed 0):
  overview.png        per coarse class: ACC own and kNN@20 coarse accuracy of the references, and each ksub run's change against the first
  coarse.png          kNN@20 coarse confusion of the reference embedding, and each ksub run's change of it
  coarse_errors.png   the main (first ksub) run's most frequent coarse confusions: misclassified test images over their nearest train image
  subclasses.png      per coarse class, each subclass's matched share (recall in its own Hungarian-matched cluster) under every run
  cards_<run>.png     the run's lowest-recall subclasses; cards_<run>_vs_ref.png its largest losses against the reference. Each row:
                      images of subclass A in A's largest own cluster, next to B's images there (a merge) or A's other images (a split)
  contingency.png     subclass x own cluster shares of the weakest coarse classes, reference vs main run
  classes.csv, subclasses.csv, coarse_pairs.csv, summary.md (provenance, exclusion note, tables).
Fine labels are read for evaluation only (lsgen/eval).
"""
import argparse
import logging
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from lsgen.data.labels import coarse_classes, load_labels  # noqa: E402
from lsgen.data.splits import load_split  # noqa: E402
from lsgen.eval.neighbours import failure_category, subclass_recall  # noqa: E402
from lsgen.eval.report import exclusion_note  # noqa: E402
from lsgen.eval.representation import l2norm  # noqa: E402
from lsgen.features.extract import read_csv  # noqa: E402
from lsgen.utils import REPO_ROOT, git_hash, load_config, setup_logging  # noqa: E402

log = logging.getLogger("ksub_failures")
# references/palette.md of the dataviz skill: categorical order, text inks, diverging blue (better) <-> grey <-> red (worse)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, A_COL, B_COL = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("worse_better", ["#ec4647", "#efefef", "#257de0"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0f4a96"])
FINE_NAMES = {}  # fine id -> name, filled in main() from the labels (evaluation only)
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.titlesize": 9, "axes.titleweight": "bold", "figure.dpi": 110})


def short_names(fine_ids, width=30):
    return [FINE_NAMES[f][:width] for f in fine_ids]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def embeddings(derived, stem, split, ids):
    files, x = read_csv(derived / "features" / stem / f"{split}.csv")
    return l2norm(pd.DataFrame(x, index=[f[:-4] for f in files]).loc[ids].to_numpy())


def knn(train_x, train_y, test_x, k):
    """kNN@k coarse prediction of every test image and the index of its nearest train image."""
    model = KNeighborsClassifier(k).fit(train_x, train_y)
    return model.predict(test_x), model.kneighbors(test_x, 1, return_distance=False)[:, 0]


def class_means(z, fine):
    """Unit-norm mean embedding of every subclass: Series of vectors indexed by fine id."""
    return pd.Series({f: (lambda m: m / np.linalg.norm(m))(z[fine == f].mean(0)) for f in np.unique(fine)})


def evaluate_run(spec, seed, ctx):
    """One run and seed: per-subclass recall table, number of own clusters per coarse class (all splits), kNN coarse predictions, and
    (for the figures) z, nearest train image, clusters."""
    t = pd.read_csv(ctx["derived"] / "ksub_clusters" / f"{spec['clusters']}_s{seed}.csv").set_index("id")
    k = t.groupby("make_id").cluster.nunique()
    t = t.loc[ctx["test_ids"]]  # conflicting images are not in test_ids (load_split)
    fine = ctx["labels"].fine_id.loc[ctx["test_ids"]].to_numpy()
    sub = pd.concat([subclass_recall(fine[t.make_id.to_numpy() == c], t.cluster[t.make_id == c].to_numpy()).assign(make_id=c)
                     for c in np.unique(t.make_id)])
    stem = spec["features"].format(seed=seed) + "_" + ctx["size"]
    if stem not in ctx["knn_cache"]:
        train_x = embeddings(ctx["derived"], stem, "train", ctx["train_ids"])
        test_x = embeddings(ctx["derived"], stem, "test", ctx["test_ids"])
        pred, nn = knn(train_x, ctx["train_coarse"], test_x, ctx["k"])
        ctx["knn_cache"] = {stem: (test_x, pred, nn)}  # keep one: frozen references share their features across seeds
    test_x, pred, nn = ctx["knn_cache"][stem]
    return {"sub": sub, "k": k, "pred": pred, "nn": nn, "z": test_x, "cluster": t.cluster.to_numpy(), "stem": stem}


def acc_own(sub):
    """Hungarian ACC of the own clustering per coarse class (classes with >= 2 subclasses in test) = matched images / images."""
    g = sub.assign(hit=sub.matched * sub.n).groupby("make_id")
    return (g.hit.sum() / g.n.sum())[g.size() >= 2]


# ---- figures
def figure_overview(classes, names, runs, refs, path):
    """Heatmaps (ACC own, kNN coarse accuracy): references as values, ksub runs coloured by their change against refs[0]. When a run
    does not use K_c (unknown K), a third panel shows each run's number of own clusters, coloured by its difference from K_c."""
    order = classes[classes.run == refs[0]].set_index("make_id").acc_own.dropna().sort_values().index  # classes with >= 2 subclasses
    panels = [("acc_own", "ACC own (own clusters, Hungarian)"), ("knn_coarse", "kNN@20 coarse accuracy")]
    unknown_k = (classes.k != classes.K_c).any()
    panels += [("k", "own clusters K vs K_c (red fewer, blue more)")] if unknown_k else []
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 + 1.2 * len(runs) * len(panels), 1.2 + 0.24 * len(order)), constrained_layout=True)
    if unknown_k:
        figure_k(axes[-1], classes, names, runs, order)
    for ax, (col, title) in zip(axes, panels[:2]):
        mean = classes.pivot(index="make_id", columns="run", values=col).loc[order, runs]
        lo = classes.pivot(index="make_id", columns="run", values=f"{col}_min").loc[order, runs]
        hi = classes.pivot(index="make_id", columns="run", values=f"{col}_max").loc[order, runs]
        ref = mean[refs[0]]
        delta = mean.sub(ref, axis=0)
        ax.imshow(delta.to_numpy(float), cmap=DIVERGING, vmin=-0.1, vmax=0.1, aspect="auto")
        for i in range(len(order)):
            for j, r in enumerate(runs):
                if np.isnan(mean.iloc[i, j]):
                    continue
                text = f"{mean.iloc[i, j]:.3f}"
                if r != refs[0]:
                    d = delta.iloc[i, j]
                    sure = (lo.iloc[i, j] > ref.iloc[i]) or (hi.iloc[i, j] < ref.iloc[i])  # every seed on the same side of the reference
                    text += f"\n{d:+.3f}{'*' if sure else ''}"
                ax.text(j, i, text, ha="center", va="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(runs)), [textwrap.fill(r, 9) for r in runs], fontsize=7)
        ax.set_yticks(range(len(order)), [f"{names.coarse_name[c]} (K {names.K_c[c]})" for c in order])
        ax.xaxis.tick_top()
        ax.set_title(title, pad=24)
        ax.tick_params(length=0)
    axes[-1].set_title(panels[-1][1], pad=24)
    fig.suptitle(f"Per coarse class, test: value and change against {refs[0]} (blue better, red worse; * every seed on the same side)",
                 fontsize=9, color=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_k(ax, classes, names, runs, order):
    """Each run's mean number of own clusters per coarse class, coloured by K - K_c (relative), K_c in the row labels."""
    k = classes.pivot(index="make_id", columns="run", values="k").loc[order, runs]
    k_c = names.K_c.loc[order].to_numpy()[:, None]
    ax.imshow((k - k_c) / k_c, cmap=DIVERGING, vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(len(order)):
        for j in range(len(runs)):
            ax.text(j, i, f"{k.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(runs)), [textwrap.fill(r, 9) for r in runs], fontsize=7)
    ax.set_yticks(range(len(order)), [f"{names.coarse_name[c]} (K {names.K_c[c]})" for c in order])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)


def confusion(true, pred, classes):
    m = pd.crosstab(pd.Categorical(true, classes), pd.Categorical(pred, classes), dropna=False).to_numpy(float)
    return m / m.sum(1, keepdims=True)


def figure_coarse(conf, names, refs, ksub, path):
    """Off-diagonal kNN coarse confusion of the reference embedding, then each ksub run's change (red: more confusion)."""
    labels = [names.coarse_name[c] for c in names.index]
    n = len(labels)
    panels = [refs[0]] + ksub
    size = max(3.2, 0.32 * n)
    fig, axes = plt.subplots(1, len(panels), figsize=(size * len(panels), size + 0.8), constrained_layout=True)
    ref = conf[refs[0]].copy()
    np.fill_diagonal(ref, np.nan)
    for ax, r in zip(axes, panels):
        if r == refs[0]:
            m, cmap, vmin, vmax, title = ref, SEQUENTIAL, 0, max(np.nanmax(ref), 1e-3), f"{r.split(' ')[0]}: confusion rate"
        else:
            m = conf[r] - conf[refs[0]]
            np.fill_diagonal(m, np.nan)
            lim = max(np.nanmax(np.abs(m)), 1e-3)
            m, cmap, vmin, vmax, title = -m, DIVERGING, -lim, lim, f"{r}: change"
        ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        if n <= 20:
            for i in range(n):
                for j in range(n):
                    v = (ref if r == refs[0] else -m)[i, j]
                    if i != j and abs(v) >= 0.005:
                        ax.text(j, i, f"{100 * v:+.1f}" if r != refs[0] else f"{100 * v:.1f}", ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(n), labels, rotation=90, fontsize=6 if n > 20 else 7)
        ax.set_yticks(range(n), labels if ax is axes[0] else [""] * n, fontsize=6 if n > 20 else 7)
        ax.set_xlabel("predicted coarse class (kNN@20)")
        ax.set_title(title)
        ax.tick_params(length=0)
    axes[0].set_ylabel("true coarse class")
    fig.suptitle("Coarse confusion on test in % of the true class (reference: rate; ksub: change, red = more confusion)", fontsize=9, color=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def show(ax, path, colour=None):
    ax.imshow(Image.open(path).convert("RGB"), interpolation="nearest" if Image.open(path).size[0] < 64 else "antialiased")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(colour is not None)
        s.set_color(colour or GRID)
        s.set_linewidth(2.5)


def figure_coarse_errors(pairs, main, res, ctx, names, path, n_img):
    """For the main run's most frequent confusions (seed 0): test images classified as the wrong coarse class (top), each over its
    nearest train image (bottom). The class is predicted by a vote of the 20 nearest train images, so the nearest one can still be of
    the true class."""
    lab, true = ctx["labels"], ctx["test_coarse"]
    wrap = lambda s: textwrap.fill(s, 22)  # noqa: E731
    fig = plt.figure(figsize=(1.6 * n_img + 0.9, 3.9 * len(pairs) + 0.6), constrained_layout=True)
    fig.suptitle(f"{main}, seed 0: test images put in the wrong coarse class.\nTop: the test image and its true subclass. "
                 "Bottom: its nearest train image. The class is a vote of the 20 nearest train images; only the nearest is shown.",
                 fontsize=9, color=INK2)
    for sf, row in zip(np.atleast_1d(fig.subfigures(len(pairs), 1)), pairs.itertuples()):
        t_name, p_name = names.coarse_name[row.true], names.coarse_name[row.pred]
        sf.suptitle(f"{t_name} classified as {p_name}: {row.rate:.1%} of {t_name} test images ({row.rate_ref:.1%} with the reference)",
                    fontsize=9, fontweight="bold", x=0.02, ha="left")
        axes = sf.subplots(2, n_img, squeeze=False)
        axes[0, 0].set_ylabel(f"test image\n(true: {t_name})", fontsize=7.5, color=A_COL)
        axes[1, 0].set_ylabel("nearest\ntrain image", fontsize=7.5, color=B_COL)
        idx = np.flatnonzero((true == row.true) & (res["pred"] == row.pred))[:n_img]
        for j in range(n_img):
            if j >= len(idx):
                axes[0, j].axis("off"), axes[1, j].axis("off")
                continue
            test_id, nn_id = ctx["test_ids"][idx[j]], ctx["train_ids"][res["nn"][idx[j]]]
            show(axes[0, j], ctx["images"] / f"{test_id}.png", A_COL)
            show(axes[1, j], ctx["images"] / f"{nn_id}.png", B_COL)
            axes[0, j].set_title(wrap(lab.fine_name[test_id]), fontsize=6.5, fontweight="normal")
            axes[1, j].set_title(wrap(f"{lab.coarse_name[nn_id]}: {lab.fine_name[nn_id]}"), fontsize=6.5, fontweight="normal")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def balanced_columns(sizes, ncols):
    """Assign panels (in order) to ncols columns of roughly equal total size."""
    cols, load = [[] for _ in range(ncols)], np.zeros(ncols)
    for i, s in enumerate(sizes):
        j = int(load.argmin())
        cols[j].append(i)
        load[j] += s + 4
    return cols


def figure_subclasses(subs, names, runs, refs, main, order, path):
    """Small multiples, one per coarse class: each subclass's matched share under every run, sorted by the main run's."""
    marker = {r: "D" if r in refs[1:] else "o" for r in runs}
    colour = {r: SERIES[i] for i, r in enumerate(x for x in runs if x not in refs)} | {r: INK2 for r in refs}
    wide = subs.pivot_table(index=["make_id", "fine_id"], columns="run", values="matched")
    sizes = [len(wide.loc[c]) for c in order]
    ncols = 2 if len(order) <= 10 else 4
    cols = balanced_columns(sizes, ncols)
    height = max(sum(sizes[i] + 4 for i in col) for col in cols) * 0.13
    fig = plt.figure(figsize=(5.2 * ncols, height + 0.8), constrained_layout=True)
    outer = fig.add_gridspec(1, ncols)
    for k, col in enumerate(cols):
        inner = outer[k].subgridspec(len(col), 1, height_ratios=[sizes[i] + 4 for i in col]) if col else None
        for row, i in enumerate(col):
            c = order[i]
            ax = fig.add_subplot(inner[row])
            w = wide.loc[c].sort_values(main, ascending=False)
            y = np.arange(len(w))
            ax.hlines(y, w[refs[0]], w[main], color=GRID, lw=2, zorder=1)
            for r in runs:
                face = "none" if r in refs else colour[r]
                ax.scatter(w[r], y, s=16, marker=marker[r], facecolors=face, edgecolors=colour[r], lw=1, zorder=3 if r == main else 2,
                           label=r)
            ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
            ax.set_yticks(y, short_names(w.index), fontsize=5.5)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(len(w) - 0.5, -0.5)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_title(f"{names.coarse_name[c]} (K {names.K_c[c]})", loc="left")
            ax.tick_params(length=0)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(runs), frameon=False)
    fig.supxlabel("matched share: test images of the subclass in its Hungarian-matched own cluster (mean over seeds; < 0.5 = failed)",
                  color=INK2, fontsize=8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


CATEGORY_TEXT = {"run only": "fails only with this run", "shared": "fails with the reference too",
                 "fixed": "fixed by this run", "ok": "recovered by both"}


def figure_cards(cards, run, res, refs, ctx, names, path, n_img, title):
    """One row per failing subclass A (seed 0): A's images in A's largest own cluster (blue) and, if that cluster also holds another
    subclass B, B's images there (orange: a merge); otherwise A's images in its other clusters (grey: a split)."""
    if cards.empty:
        return
    height = 1.7 * len(cards) + 0.9
    fig = plt.figure(figsize=(4.4 + 2.0 * n_img, height))
    gs = fig.add_gridspec(len(cards), 2 * n_img + 2, width_ratios=[4.4] + [1] * n_img + [0.2] + [1] * n_img, wspace=0.05, hspace=0.75,
                          top=1 - 0.8 / height, bottom=0.1 / height, left=0.01, right=0.99)
    fine = ctx["labels"].fine_id.loc[ctx["test_ids"]].to_numpy()
    for r, card in enumerate(cards.itertuples()):
        in_class = ctx["test_coarse"] == card.make_id
        cl = res["cluster"]
        a_idx = np.flatnonzero(in_class & (fine == card.fine_id))
        top = pd.Series(cl[a_idx]).mode().iloc[0]
        a_in = a_idx[cl[a_idx] == top]
        merged = card.partner >= 0
        if merged:  # B's images in A's largest cluster
            right, right_col = np.flatnonzero(in_class & (fine == card.partner) & (cl == top)), B_COL
            what = f"merged with B: {FINE_NAMES[card.partner]}"
            right_head = f"B in the same cluster ({len(right)} images)"
        else:  # A has its largest cluster to itself; show A's images in its other clusters
            right, right_col = a_idx[cl[a_idx] != top], INK2
            what = f"split over {len(np.unique(cl[a_idx]))} clusters"
            right_head = f"A's other {len(right)} images, in other clusters"
        recall = f"{refs[0]} {card.ref:.0%}" + (f", {refs[1]} {card.ref2:.0%}" if len(refs) > 1 else "")
        seeds = " / ".join(f"{float(v):.0%}" for v in card.seeds.split())
        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        ax.text(0, 1.0, textwrap.fill(f"A: {FINE_NAMES[card.fine_id]}", 52), va="top", fontsize=8, fontweight="bold", color=A_COL)
        lines = [what,
                 f"{names.coarse_name[card.make_id]} (K {names.K_c[card.make_id]}): {CATEGORY_TEXT[card.category]}",
                 f"A's images grouped correctly: {recall}; this run {card.matched:.0%} (seeds {seeds})"]
        if merged:
            cos = float(res["means"][card.fine_id] @ res["means"][card.partner])
            cos_ref = float(ctx["ref_means"][card.fine_id] @ ctx["ref_means"][card.partner])
            lines.append(f"similarity of A and B: DINOv3-L {cos_ref:.2f} -> this run {cos:.2f}")
        ax.text(0, 0.62, "\n".join(textwrap.fill(s, 62) for s in lines), va="top", fontsize=7, color=INK, linespacing=1.35)
        for k, (idx, colour, head) in enumerate([(a_in, A_COL, f"A in its largest cluster ({len(a_in)} of {len(a_idx)} images)"),
                                                 (right, right_col, right_head)]):
            for j in range(n_img):
                axi = fig.add_subplot(gs[r, 1 + j + k * (n_img + 1)])
                if j < len(idx):
                    show(axi, ctx["images"] / f"{ctx['test_ids'][idx[j]]}.png", colour)
                else:
                    axi.axis("off")
                if j == 0:
                    axi.text(0, 1.06, head, transform=axi.transAxes, fontsize=7, color=colour, fontweight="bold", va="bottom")
    fig.suptitle(f"{run}: {title}\nEach row is one subclass A that fails (under half of its test images in its own cluster; seed 0). "
                 "Orange: the cluster mixes A with B (a merge). Grey: A is spread over several clusters (a split).",
                 fontsize=9, color=INK2, y=1 - 0.08 / height)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def matched_order(fine, cluster):
    """Row-normalised subclass x cluster shares, columns in Hungarian order (unmatched clusters last)."""
    y, yi = np.unique(fine, return_inverse=True)
    c, ci = np.unique(cluster, return_inverse=True)
    m = np.zeros((len(y), len(c)))
    np.add.at(m, (yi, ci), 1)
    r, col = linear_sum_assignment(-m)
    cols = list(col[np.argsort(r)]) + [j for j in range(len(c)) if j not in set(col)]
    return y, m[:, cols] / m.sum(1, keepdims=True)


def figure_contingency(classes_shown, results, refs, main, ctx, names, path):
    fine = ctx["labels"].fine_id.loc[ctx["test_ids"]].to_numpy()
    n = len(classes_shown)
    fig, axes = plt.subplots(n, 2, figsize=(10, sum(max(3, 0.12 * names.K_c[c]) for c in classes_shown) + 0.8), squeeze=False,
                             constrained_layout=True, height_ratios=[max(3, 0.12 * names.K_c[c]) for c in classes_shown])
    for i, c in enumerate(classes_shown):
        m = ctx["test_coarse"] == c
        for j, r in enumerate([refs[0], main]):
            y, share = matched_order(fine[m], results[r][0]["cluster"][m])
            ax = axes[i, j]
            ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.set_yticks(range(len(y)), short_names(y, 26) if j == 0 else [""] * len(y), fontsize=5 if len(y) > 25 else 6)
            ax.set_xticks([])
            ax.set_xlabel("own clusters (Hungarian order, seed 0)")
            ax.set_title(f"{names.coarse_name[c].split(',')[0]}: {r}, ACC own {ctx['acc'][(r, c)]:.3f}", loc="left")
            ax.tick_params(length=0)
    fig.suptitle("Subclass x own cluster, share of the subclass's test images (diagonal = recovered; off-diagonal mass = merges / splits)",
                 fontsize=9, color=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ksub_failures_maskcon_new.yaml")
    cfg = load_config(ap.parse_args().config)
    setup_logging()
    dcfg = load_config(REPO_ROOT / cfg["data_config"])
    derived, splits = Path(dcfg["derived_root"]), Path(dcfg["data_root"]) / "splits"
    out = Path(dcfg["reports_root"]) / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(derived, dcfg["data_root"], cfg["labels"])
    names = coarse_classes(dcfg["data_root"], cfg["labels"])
    FINE_NAMES.update(labels.drop_duplicates("fine_id").set_index("fine_id").fine_name.to_dict())
    test_ids, train_ids = load_split(splits, "test", labels=cfg["labels"]), load_split(splits, "train", labels=cfg["labels"])
    ctx = {"derived": derived, "labels": labels, "test_ids": test_ids, "train_ids": train_ids, "k": cfg["k"],
           "size": cfg["crop"].split("_")[-1], "images": derived / cfg["crop"], "knn_cache": {},
           "train_coarse": labels.make_id.loc[train_ids].to_numpy(), "test_coarse": labels.make_id.loc[test_ids].to_numpy()}
    refs, runs = cfg["references"], list(cfg["runs"])
    ksub = [r for r in runs if r not in refs]
    main_run = ksub[0]
    fine = labels.fine_id.loc[test_ids].to_numpy()

    results, subs, classes, conf, pairs = {}, [], [], {}, []
    for r in runs:
        results[r] = []
        for seed in cfg["seeds"]:
            log.info("%s seed %d", r, seed)
            res = evaluate_run(cfg["runs"][r], seed, ctx)
            if seed == cfg["seeds"][0]:
                res["means"] = class_means(res["z"], fine)
            res.pop("z")
            results[r].append(res)
            subs.append(res["sub"].assign(run=r, seed=seed))
            knn_ok = pd.Series(res["pred"] == ctx["test_coarse"]).groupby(ctx["test_coarse"]).mean()
            classes.append(pd.DataFrame({"acc_own": acc_own(res["sub"]), "knn_coarse": knn_ok, "k": res["k"]}).rename_axis("make_id").reset_index()
                           .assign(run=r, seed=seed))
        conf[r] = np.mean([confusion(ctx["test_coarse"], x["pred"], names.index) for x in results[r]], 0)
    ctx["ref_means"] = results[refs[0]][0]["means"]

    # per coarse class
    classes = pd.concat(classes)
    g = classes.groupby(["run", "make_id"])
    classes = g[["acc_own", "knn_coarse", "k"]].mean().join(g[["acc_own", "knn_coarse"]].min().add_suffix("_min")).join(
        g[["acc_own", "knn_coarse"]].max().add_suffix("_max")).reset_index()
    classes = classes.join(names, on="make_id")
    classes.to_csv(out / "classes.csv", index=False)
    ctx["acc"] = classes.set_index(["run", "make_id"]).acc_own.to_dict()
    ctx["k"] = classes.set_index(["run", "make_id"]).k.to_dict()

    # per subclass: mean over seeds, partner from seed 0, category against the references
    s = pd.concat(subs)
    per_seed = s.pivot_table(index=["make_id", "fine_id"], columns=["run", "seed"], values="matched")
    agg = s.groupby(["run", "make_id", "fine_id"]).agg(n=("n", "first"), matched=("matched", "mean"), merged=("merged", "mean"),
                                                        top_share=("top_share", "mean"))
    seed0 = s[s.seed == cfg["seeds"][0]].set_index(["run", "make_id", "fine_id"])[["partner", "partner_n"]]
    sub = agg.join(seed0).reset_index()
    ref = sub[sub.run == refs[0]].set_index(["make_id", "fine_id"]).matched
    sub["ref"] = ref.loc[list(zip(sub.make_id, sub.fine_id))].to_numpy()
    if len(refs) > 1:
        sub["ref2"] = sub[sub.run == refs[1]].set_index(["make_id", "fine_id"]).matched.loc[list(zip(sub.make_id, sub.fine_id))].to_numpy()
    sub["category"] = failure_category(sub.ref, sub.matched)
    sub["seeds"] = [" ".join(f"{v:.2f}" for v in per_seed.loc[(c, f), r]) for r, c, f in zip(sub.run, sub.make_id, sub.fine_id)]
    sub = sub.join(names, on="make_id")
    sub["fine_name"] = sub.fine_id.map(FINE_NAMES)
    sub["partner_name"] = sub.partner.map(FINE_NAMES)
    multi = sub.groupby(["run", "make_id"]).fine_id.transform("size") >= 2
    sub = sub[multi]
    sub.to_csv(out / "subclasses.csv", index=False)

    # coarse confusion pairs
    for r in runs:
        m = conf[r]
        for i, a in enumerate(names.index):
            for j, b in enumerate(names.index):
                if i != j and m[i, j] > 0:
                    pairs.append({"run": r, "true": a, "pred": b, "rate": m[i, j], "rate_ref": conf[refs[0]][i, j]})
    pairs = pd.DataFrame(pairs)
    pairs["true_name"], pairs["pred_name"] = names.coarse_name.loc[pairs.true].to_numpy(), names.coarse_name.loc[pairs.pred].to_numpy()
    pairs.sort_values(["run", "rate"], ascending=[True, False]).to_csv(out / "coarse_pairs.csv", index=False)

    # figures
    order = classes.query("run == @main_run").set_index("make_id").acc_own.dropna().sort_values().index[:cfg["max_panels"]]
    figure_overview(classes, names, runs, refs, out / "overview.png")
    figure_coarse(conf, names, refs, ksub, out / "coarse.png")
    top_pairs = pairs[pairs.run == main_run].nlargest(cfg["n_pairs"], "rate")
    figure_coarse_errors(top_pairs, main_run, results[main_run][0], ctx, names, out / "coarse_errors.png", cfg["n_images"] + 1)
    figure_subclasses(sub, names, runs, refs, main_run, list(order), out / "subclasses.png")
    for r in ksub:
        mine = sub[(sub.run == r) & (sub.matched < 0.5)]
        figure_cards(mine.nsmallest(cfg["n_cards"], "matched"), r, results[r][0], refs, ctx, names, out / f"cards_{slug(r)}.png",
                     cfg["n_images"], "lowest-recall subclasses")
        drops = sub[(sub.run == r) & (sub.category == "run only")].assign(d=lambda d: d.matched - d.ref).nsmallest(cfg["n_cards"], "d")
        figure_cards(drops, r, results[r][0], refs, ctx, names, out / f"cards_{slug(r)}_vs_ref.png", cfg["n_images"],
                     f"subclasses this run loses that {refs[0]} recovers")
    figure_contingency(list(order[:cfg["n_contingency"]]), results, refs, main_run, ctx, names, out / "contingency.png")

    # summary
    removed = exclusion_note(splits, labels=cfg["labels"])["excluded_conflicting_images"]
    wide = classes.pivot_table(index="coarse_name", columns="run", values="acc_own")[runs].round(3)
    k_wide = classes.pivot_table(index=["coarse_name", "K_c"], columns="run", values="k")[runs].round(1)
    counts = sub.groupby(["run", "category"]).size().unstack(fill_value=0).reindex(runs)
    worst = sub[(sub.run == main_run) & (sub.category == "run only")].assign(d=lambda d: d.matched - d.ref).nsmallest(15, "d")
    shared = sub[(sub.run == main_run) & (sub.category == "shared")].nsmallest(15, "matched")
    cols = ["coarse_name", "fine_name", "n", "ref", "matched", "seeds", "partner_name"]
    (out / "summary.md").write_text(f"""\
# ksub failures on test: {cfg['labels']}

Written at git `{git_hash()}` from `{cfg['_config_path']}`; seeds {cfg['seeds']}. **{sum(removed.values())} conflicting images ({removed})
are excluded from every split.** Runs (cluster file stem / feature stem): {'; '.join(f"`{r}` = {v['clusters']} / {v['features']}" for r, v in
cfg['runs'].items())}. {cfg['selection']}

Matched share = share of a subclass's test images in its Hungarian-matched own cluster; failed = < 0.5. Category against
`{refs[0]}`: run only = the run fails and the reference does not; shared = both fail; fixed = only the reference fails.
Partner = the other subclass with most images in the subclass's largest own cluster (seed 0). kNN coarse = kNN@{cfg['k']} on train.

## ACC own per coarse class (mean over seeds)

{wide.reset_index().to_markdown(index=False)}

## Own clusters K per coarse class (mean over seeds; all splits)

{k_wide.reset_index().to_markdown(index=False)}

## Subclasses per category

{counts.reset_index().to_markdown(index=False)}

## {main_run}: largest losses against {refs[0]}

{worst[cols].round(3).to_markdown(index=False)}

## {main_run}: hardest shared failures

{shared[cols].round(3).to_markdown(index=False)}

## {main_run}: most frequent coarse confusions (kNN@{cfg['k']}, share of the true class)

{top_pairs.assign(**{c: top_pairs[c].round(4) for c in ['rate', 'rate_ref']})[['true_name', 'pred_name', 'rate', 'rate_ref']]
  .to_markdown(index=False)}
""")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
