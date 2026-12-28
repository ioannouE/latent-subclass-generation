"""Combine the Phase B replays with iteration 2 and separately identified archives."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "iteration2/results"
OUT = ROOT / "results"
DATA = {"maskcon_new": ("Cars", 8), "cifar100": ("CIFAR-100", 20),
        "breeds_living17": ("Living-17", 17), "breeds_entity30": ("Entity-30", 30)}
HEADS = {"bucsfr_ward": "BuCSFR", "falcon_ward": "FALCON", "maskcon_ward": "MaskCon",
         "grafit_ward": "Grafit"}
SPRINT = {"pooled_joint": "Joint pooled", "ward_joint": "Joint Ward", "conditional": "Conditional",
          "pooled_concat": "Concat pooled", "pooled": "KSub pooled", "dino": "DINOv3-L"}
DISC = {"bucsfr_own": "BuCSFR prototypes", "falcon_own": "FALCON classifier", "george_own": "GEORGE",
        "deepdpm_own": "DeepDPM", "leiden_own": "Leiden", "hdbscan_own": "HDBSCAN"}
METRICS = {"coarse": "R1 20-NN %", "recall1": "R2 R@1 %", "acc_oracle": "R2 ACC† %",
           "d01": "R3 0/1", "d12": "R3 1/2", "var_ratio": "R4 var", "pr_subclass": "R4 rank",
           "ari_seeds": "R5 init", "ari_boot": "R5 boot"}
DISC_METRICS = {"acc": "ACC %", "coverage": "Coverage %", "k_error": "K MAE",
                "ari": "ARI", "nmi": "NMI"}
NOTES = [
    "Each dataset has its own tables. The matched runs use frozen DINOv3-L and three seeds. "
    "Average parents equally within a seed, then average seeds. The split loader drops conflicting images.",
    "R1 is coarse 20-NN accuracy against training images. R2 R@1 retrieves another test image within the parent. "
    "R2 ACC† supplies the true number of subclasses to test-only PCA-50 and k-means evaluation.",
    "R3 uses mean squared distances within subclass (0), between subclasses of one parent (1) and across parents (2). "
    "Smaller ratios indicate stronger relative separation.",
    "R4 reports within-subclass variance fraction and mean participation ratio. Interpret these alongside separation. "
    "Rank also depends on feature width and sample size.",
    "R5 reports oracle-K k-means stability on test embeddings. Init uses pairwise ARI across three initializations. "
    "Boot uses average ARI against 20 resampled fits. This does not measure training-seed stability or discovery accuracy.",
    "The discovery table uses training-derived counts and held-out queries. Joint, concatenation and DINO use Ward counts. "
    "FALCON uses their sum. GEORGE, DeepDPM, Leiden and HDBSCAN partition DINO features, so they share its representation diagnostics.",
    "Phase B used feature dropout and 128-dimensional heads. BuCSFR uses published initial budgets on Cars and CIFAR, "
    "and transfers the CIFAR settings to BREEDS. GEORGE runs only the clustering stage. These adaptations cannot establish general SOTA.",
    "Archived test runs differ in training, backbone and seed count. A star indicates use of fine counts and ‡ a count-informed bound. "
    "The archived labels below distinguish those runs from Phase B. The test sets have already been inspected."
]


def collect():
    rows = []
    for dataset, (label, n) in DATA.items():
        for seed in range(3):
            for base, methods in [(OLD, SPRINT), (OUT, HEADS)]:
                path = base / dataset / f"s{seed}/r15.csv"
                raw = pd.read_csv(path)
                raw = raw[raw.method.isin(methods)].copy()
                assert raw.seed.eq(seed).all() and set(raw.method) == set(methods)
                assert not raw.duplicated(["method", "make_id"]).any()
                assert raw.groupby("method").size().eq(n).all()
                assert np.isfinite(raw[list(METRICS)]).all().all()
                raw["replay_gap"] = (raw.recall_check - raw.recall1).abs()
                rows.append(raw.assign(dataset=label, method=raw.method.map(methods),
                                       source=str(path.relative_to(ROOT.parents[1]))))
    return pd.concat(rows, ignore_index=True)


def format_table(frame, metrics):
    table = frame[list(metrics)].rename(columns=metrics).copy()
    for col in table:
        if col.endswith("%"):
            table[col] *= 100
    table.index.name = "Method"
    return table.reset_index()


def add_sheet(book, name, blocks):
    sheet = book.create_sheet(name)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B3"
    sheet.column_dimensions["A"].width = 32
    for i in range(2, 13):
        sheet.column_dimensions[get_column_letter(i)].width = 14
    for title, table in blocks:
        sheet.append([title])
        row = sheet.max_row
        sheet.merge_cells(start_row=row, end_row=row, start_column=1, end_column=11)
        sheet.row_dimensions[row].height = 26
        sheet.cell(row, 1).fill = PatternFill("solid", fgColor="17344E")
        sheet.cell(row, 1).font = Font(bold=True, color="FFFFFF", size=12)
        sheet.append(table.columns.tolist())
        for cell in sheet[sheet.max_row]:
            cell.font = Font(bold=True, color="185966")
        for idx, values in enumerate(table.itertuples(index=False, name=None)):
            sheet.append(values)
            highlight = values[0] in ("Joint pooled", "Joint Ward")
            for cell in sheet[sheet.max_row]:
                cell.fill = PatternFill("solid", fgColor="D1F2EB" if highlight else
                                        ("F0F5F9" if idx % 2 == 0 else "FFFFFF"))
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"
        sheet.append([])


def main():
    raw = collect()
    gap = raw[raw.replay_gap > 1e-5]
    print(gap[["dataset", "method", "seed", "make_id", "replay_gap"]])
    replay_note = ("Phase B R2 ACC† and R5 use CPU replays of the saved heads. Recall@1 uses the original "
                   f"GPU scores. {len(gap)} of {len(raw[raw.method.isin(HEADS.values())])} Phase B parent-seed "
                   f"records differ by more than 0.001 percentage points on replay. The maximum difference "
                   f"is {100*raw.replay_gap.max():.3f} points.")
    notes = [*NOTES, replay_note]
    seeds = raw.groupby(["dataset", "method", "seed", "source"])[list(METRICS)].mean().reset_index()
    archive = pd.read_csv(OLD / "summary_test/r15_seeds.csv")
    archive = archive[archive.source.str.startswith("reports/")].copy()
    for source in archive.source:
        assert json.loads((ROOT.parents[1] / source / "summary.json").read_text())["split"] == "test"
    archive.method = archive.method.str.replace("†", "‡", regex=False)
    combined = pd.concat([seeds.assign(protocol="Matched"), archive[seeds.columns].assign(protocol="Archive")])
    combined.to_csv(ROOT / "R1_R5_seeds.csv", index=False)
    discovery = pd.read_csv(OUT / "summary.csv")
    book = Workbook()
    guide = book.active
    guide.title = "Guide"
    guide.column_dimensions["A"].width = 118
    lines = ["# Phase B · R1–R5 by dataset", "", *sum(([t, ""] for t in notes), [])]
    for i, note in enumerate([lines[0][2:], *notes], 1):
        cell = guide.cell(i, 1, note)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.font = Font(bold=i == 1, size=13 if i == 1 else 11, color="17344E")
        guide.row_dimensions[i].height = 54
    mean = seeds.groupby(["dataset", "method"])[list(METRICS)].mean()
    pooled = format_table(mean.xs("Joint pooled", level="method").loc[[v[0] for v in DATA.values()]], METRICS)
    pooled.rename(columns={"Method": "Dataset"}, inplace=True)
    avg = format_table(mean.groupby(level="method").mean().loc[list(SPRINT.values()) + list(HEADS.values())], METRICS)
    summaries = [("Joint pooled by dataset", pooled), ("Equal-weight average over four datasets", avg)]
    add_sheet(book, "Overview", summaries)
    for title, table in summaries:
        lines += [f"## {title}", "", table.to_markdown(index=False, floatfmt=".3f"), ""]
    for dataset, (label, _) in DATA.items():
        matched = seeds[seeds.dataset == label].groupby("method")[list(METRICS)].mean()
        matched = matched.loc[list(SPRINT.values()) + list(HEADS.values())]
        names = {k: SPRINT[k] for k in ("pooled_joint", "ward_joint", "pooled_concat", "dino")}
        names.update(DISC)
        disc = discovery[discovery.dataset == dataset].set_index("method").loc[list(names)].rename(index=names)
        old = archive[archive.dataset == label].groupby("method")
        context = format_table(old[list(METRICS)].mean(), METRICS)
        context.insert(1, "Runs", context.Method.map(old.size()))
        blocks = [("Matched representations", format_table(matched, METRICS)),
                  ("Discovery with estimated counts", format_table(disc, DISC_METRICS)),
                  ("Archived comparisons", context)]
        add_sheet(book, label, blocks)
        lines += [f"## {label}", ""]
        for title, table in blocks:
            lines += [f"### {title}", "", table.to_markdown(index=False, floatfmt=".3f"), ""]
    lines += ["## Reproduction", "", "From the repository root submit `sbatch codex_sprint/benchmarking_sota/r15.sh`. "
              "Once the array succeeds, run `python codex_sprint/benchmarking_sota/compare_r15.py` in the diffusion environment. "
              "See [per-seed scores and sources](R1_R5_seeds.csv) and [training protocol](README.md)."]
    (ROOT / "R1_R5.md").write_text("\n".join(lines) + "\n")
    path = ROOT / "R1_R5.xlsx"
    book.save(path)
    assert load_workbook(path, read_only=True).sheetnames == book.sheetnames


if __name__ == "__main__":
    main()
