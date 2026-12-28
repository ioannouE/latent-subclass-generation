"""Render Phase B summary and paired intervals after report.py verification."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
NAMES = {"maskcon_new": "Cars", "cifar100": "CIFAR-100", "breeds_living17": "Living-17",
         "breeds_entity30": "Entity-30"}
METHODS = {"pooled_joint": "Joint pooled", "ward_joint": "Joint Ward", "pooled_concat": "DINO + pooled KSub",
           "dino": "DINOv3-L", "bucsfr_ward": "BuCSFR (Ward)", "bucsfr_own": "BuCSFR (own)",
           "falcon_ward": "FALCON (Ward)", "falcon_own": "FALCON (own)", "maskcon_ward": "MaskCon",
           "grafit_ward": "Grafit", "george_own": "GEORGE", "deepdpm_own": "DeepDPM",
           "leiden_own": "Leiden", "hdbscan_own": "HDBSCAN"}


def render():
    scores = pd.read_csv(DATA / "summary.csv").set_index(["dataset", "method"])
    paired = pd.read_csv(DATA / "paired.csv").set_index(["metric", "comparator", "dataset"])
    assert len(scores) == len(NAMES)*len(METHODS)
    lines = ["# Phase B test results", "",
             "All 96 benchmark runs plus iteration 2 references. Parent means are averaged across seeds 0–2. "
             "The official split loader excludes conflicting images. These are exploratory comparisons on previously inspected test sets.",
             "", "## Findings", "",
             "Joint pooled has higher mean retrieval and discovery scores than every external adaptation on each dataset. "
             "For BuCSFR with shared Ward counts, the paired retrieval intervals exclude zero on all four datasets. "
             "The accuracy interval includes zero on CIFAR-100. The largest differences are on Living-17.",
             "", "Concatenating the inputs already captures much of the accuracy gain. The additional retrieval gain over concatenation "
             "is consistent across datasets. Neither Joint training recipe wins on every dataset.",
             "", "These are [frozen-feature adaptations](README.md). BuCSFR uses a teacher prototype readout for its own assignments "
             "and a student embedding for the shared readout. Their difference combines representation, counts and assignment. "
             "FALCON uses the sum of training-estimated counts. Discovery-only methods leave retrieval blank. "
             "Do not interpret the results as an end-to-end reproduction or a general SOTA claim."]
    header = ["| Method | " + " | ".join(NAMES.values()) + " |", "|---|---:|---:|---:|---:|"]
    for key, title in [("ap", "Within-parent training-gallery mAP (%)"), ("acc", "Hungarian accuracy (%)"),
                       ("k_error", "Mean absolute count error"), ("coverage", "Subclass coverage (%)")]:
        factor = 1 if key == "k_error" else 100
        lines += ["", "## " + title, "", "Mean ± sample SD across seeds.", ""] + header
        for method, name in METHODS.items():
            if key == "ap" and method.endswith("_own"):
                continue
            cells = []
            for dataset in NAMES:
                row = scores.loc[(dataset, method)]
                cells.append(f"{factor*row[key]:.2f} ± {factor*row[key+'_sd']:.2f}")
            lines.append("| " + name + " | " + " | ".join(cells) + " |")
    for key, title in [("ap", "mAP"), ("acc", "accuracy")]:
        lines += ["", "## Joint pooled minus comparator in " + title, "",
                  "Percentage points with unadjusted 95% paired intervals over parents, 10,000 bootstrap samples after averaging seeds.",
                  ""] + header
        for method, name in METHODS.items():
            if method == "pooled_joint" or (key == "ap" and method.endswith("_own")):
                continue
            cells = []
            for dataset in NAMES:
                row = paired.loc[(key, method, dataset)] * 100
                cells.append(f"{row.delta:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]")
            lines.append("| " + name + " | " + " | ".join(cells) + " |")
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    render()
