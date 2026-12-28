"""Summary plot from validation results, without re-fitting."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2] / "results/summary"
ROWS = [
    ("DINO · pooled", "baselines", "dino", "pooled_kmeans"),
    ("ksub · pooled", "baselines", "ksub", "pooled_kmeans"),
    ("DINO", "matched", "dino", "kmeans"),
    ("ksub", "matched", "ksub", "kmeans"),
    ("DINO + ksub", "matched", "concat", "kmeans"),
    ("Tree cuts", "matched", "forest", "kmeans"),
    ("Tree cuts + ksub", "matched", "combined", "kmeans"),
    ("Repaired groups", "distill", "dual", "kmeans"),
    ("Both targets", "joint", "joint", "kmeans"),
]


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.subplots_adjust(left=.21, right=.97, top=.79, bottom=.22, wspace=.15)
    for ax, dataset, title in zip(axes, ["maskcon_new", "cifar100"], ["Cars · body type", "CIFAR-100"]):
        scores = pd.read_csv(ROOT / dataset / "by_seed.csv")
        for i, (_, exp, method, readout) in enumerate(ROWS):
            sub = scores[(scores.experiment == exp) & (scores.method == method)
                         & (scores.readout == readout)]
            assert len(sub) == 3
            color = "#7a8696" if i < 2 else ("#2b5069" if i < 5 else "#007d70")
            v = sub.acc.to_numpy()*100
            ax.plot([v.min(), v.max()], [i, i], lw=2, color=color)
            ax.scatter(v.mean(), i, s=42, color=color, zorder=3)
            ax.text(v.max()+.35, i, f"{v.mean():.1f}", va="center", fontsize=9, color=color)
        ax.set_yticks(np.arange(len(ROWS)), [a[0] for a in ROWS])
        ax.set_ylim(len(ROWS)-.4, -.7)
        ax.axhline(1.5, color="#ccd6da", lw=1)
        ax.set_xlim((78, 89) if dataset == "maskcon_new" else (81, 96))
        ax.set_title(title, fontsize=12, weight="bold", loc="left")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebee")
        ax.tick_params(length=0, pad=6)
    fig.text(.04, .92, "Subclass assignment accuracy with train-fitted k-means", fontsize=16, weight="bold")
    fig.text(.04, .085, "Validation accuracy (%) averaged across coarse classes. Dots show means and lines span three seeds.", fontsize=10)
    fig.text(.04, .045, "The first two rows use pooled silhouette counts. All other rows share the Ward estimates within each seed.", fontsize=10)
    fig.savefig(ROOT / "validation.png", dpi=180)




def paired_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.085, right=.972, top=.77, bottom=.22, wspace=.28)
    fig.text(.04, .92, "Better retrieval does not always improve the partition", fontsize=16, weight="bold")
    fig.text(.04, .85, "Joint embedding minus simple DINO + ksub concatenation, in percentage points", fontsize=11)
    for ax, dataset, title in zip(axes, ["maskcon_new", "cifar100"], ["Cars · 8 body types", "CIFAR-100 · 20 superclasses"]):
        scores = pd.read_csv(ROOT / dataset / "per_class.csv")
        simple = scores[(scores.method == "concat") & (scores.readout == "kmeans")].set_index("make_id")
        joint = scores[(scores.method == "joint") & (scores.readout == "kmeans")].set_index("make_id")
        delta = (joint[["ap", "acc"]] - simple[["ap", "acc"]])*100
        assert len(delta) == len(simple)
        ax.axhline(0, color="#718393", lw=1)
        ax.axvline(0, color="#718393", lw=1)
        ax.scatter(delta.ap, delta.acc, s=56, c="#007d70", edgecolors="white", alpha=.85)
        ax.set_title(title, fontsize=12, weight="bold", loc="left")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlabel("Change in retrieval mAP")
        ax.set_ylabel("Change in assignment accuracy")
        ax.grid(color="#e5ebee")
        ax.tick_params(length=0, pad=5)
    fig.text(.04, .045, "One dot per coarse class. Each coordinate averages three seeds at identical inferred counts. Axes vary by dataset.", fontsize=10)
    fig.savefig(ROOT / "paired.png", dpi=160)


if __name__ == "__main__":
    plot()
    paired_plot()
