"""Rebuild one test comparison per dataset from completed evaluations."""
import hashlib
import json

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from compare_r15 import DATA, ROOT, METRICS, HEADS, collect, format_table, add_sheet

OUT = ROOT / "comparison"
IMAGE = "BuCSFR ResNet-50"
ORDER = ["Joint pooled", "Joint Ward", "Conditional (Ward)", "Conditional (pooled, 3A)",
         "DINOv3-L", "KSub pooled", "Concat pooled", *[m+" (head)" for m in HEADS.values()], IMAGE]
NOTES = [
    "Test means over coarse classes, then seeds 0–2. A dash means unavailable. Previously inspected test sets make these exploratory comparisons.",
    "Joint pooled and Joint Ward are our representations. Conditional (Ward) is from iteration 2. Conditional (pooled, 3A) uses another encoder and lacks oracle ACC and stability scores.",
    "R1 measures coarse 20-NN accuracy against training images. R2 measures within-parent test Recall@1 and test-only PCA-50 k-means accuracy at true K. Higher is better.",
    "R3 reports ratios of mean squared distances within subclass (0), between sibling subclasses (1) and across parents (2). Lower is better.",
    "R4 gives within-subclass variance fraction and participation ratio. Interpret with R3, feature width and sample size. Neither has a universal optimum.",
    "R5 measures true-K clustering stability by ARI across three initializations and against 20 bootstrap fits. Higher is better. These scores do not measure K selection.",
    "Heads are Phase B adaptations on frozen DINOv3-L. BuCSFR ResNet-50 uses the authors’ training code on project splits with different pretraining and capacity. Only complete three-seed sets appear.",
    "The frozen BuCSFR merge rule, GEORGE clustering, DeepDPM, Leiden and HDBSCAN reuse DINO embeddings and share the DINO row. Their native partitions are evaluated separately.",
    "Phase B uses saved GPU recall and CPU replay for oracle ACC and R5. One of 900 parent-seed recall replays differed by more than 0.001 percentage points (maximum 0.251).",
]


def build():
    OUT.mkdir(exist_ok=True)
    raw = collect()
    raw.method = raw.method.replace({**{m: m+" (head)" for m in HEADS.values()}, "Conditional":"Conditional (Ward)"})
    keys = ["dataset","method","seed","source"]
    metrics = list(METRICS)
    frames = [raw.groupby(keys, as_index=False)[metrics].mean()]
    path = ROOT.parent/"iteration3/test_results/seeds.csv"
    latest = pd.read_csv(path).query("method == 'conditional'").copy()
    latest.dataset = latest.dataset.map({k:v[0] for k,v in DATA.items()})
    latest["method"] = ORDER[3]
    latest["source"] = str(path.relative_to(ROOT.parents[1]))
    assert len(latest) == 12 and np.isfinite(latest[[k for k in metrics if k in latest]]).all().all()
    frames.append(latest)
    for tag,(label,n) in DATA.items():
        folders = [ROOT/"original_bucsfr/runs"/tag/f"s{s}" for s in range(3)]
        if not all((p/"verified.json").exists() for p in folders):
            print("Incomplete image benchmark", label)
            continue
        for s,folder in enumerate(folders):
            path = folder/"classes.csv"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((folder/"verified.json").read_text())["hashes"][path.name]
            rows = pd.read_csv(path)
            rows = rows[rows.method == IMAGE]
            assert len(rows) == rows.make_id.nunique() == n and rows.seed.eq(s).all() and rows.dataset.eq(tag).all()
            assert np.isfinite(rows[metrics]).all().all()
            frames.append(rows[metrics].mean().to_frame().T.assign(dataset=label,method=IMAGE,seed=s,
                          source=str(path.relative_to(ROOT.parents[1]))))
    seeds = pd.concat(frames,ignore_index=True)[keys+metrics]
    assert seeds.groupby(keys[:2]).seed.apply(lambda x: sorted(x)==[0,1,2]).all()
    seeds.to_csv(OUT/"seeds.csv",index=False)
    book = Workbook()
    book.remove(book.active)
    lines = ["# R1–R5 representation comparison", "", *[s+"\n" for s in NOTES],
             "[Frozen merge results](../frozen_cuts/results/REPORT.md) · [Phase B discovery](../R1_R5.md) · [Image protocol](../original_bucsfr/README.md)", ""]
    tables = []
    for label,_ in DATA.values():
        mean = seeds[seeds.dataset==label].groupby("method")[metrics].mean()
        assert set(ORDER[:-1]) <= set(mean.index) <= set(ORDER)
        table = format_table(mean.reindex(ORDER), METRICS)
        add_sheet(book,label,[(label+"   /   R1–R5   •   test means over three seeds",table)])
        ws = book[label]
        ws.column_dimensions["A"].width = 31
        ws.column_dimensions["B"].width = 17
        ws.column_dimensions["D"].width = 17
        for row in ws.iter_rows(min_row=3,max_row=2+len(table),max_col=10):
            for cell in row:
                if pd.isna(cell.value):
                    cell.value = "—"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 1
        for i,note in enumerate(NOTES, start=4+len(table)):
            ws.merge_cells(start_row=i,end_row=i,start_column=1,end_column=10)
            cell = ws.cell(i,1,note)
            cell.alignment = Alignment(wrap_text=True,vertical="center")
            cell.font = Font(size=10,color="17344E")
            cell.fill = PatternFill("solid",fgColor="F0F5F9" if i%2 else "FFFFFF")
            ws.row_dimensions[i].height = 34
        lines.extend(["## "+label,"","| "+" | ".join(table.columns)+" |", "|:---|"+"---:|"*9])
        for row in table.values:
            lines.append("| "+row[0]+" | "+" | ".join("—" if pd.isna(v) else f"{v:.3f}" for v in row[1:])+" |")
        lines.append("")
        tables.append(table.assign(Dataset=label))
    pd.concat(tables).to_csv(OUT/"means.csv",index=False)
    (OUT/"REPORT.md").write_text("\n".join(lines))
    book.save(OUT/"R1_R5.xlsx")
    saved = load_workbook(OUT/"R1_R5.xlsx")
    for table in tables:
        ws = saved[table.Dataset.iloc[0]]
        for i,row in enumerate(table.drop(columns="Dataset").values,3):
            assert ws.cell(i,1).value == row[0]
            for j,value in enumerate(row[1:],2):
                actual = ws.cell(i,j).value
                assert actual == "—" if pd.isna(value) else np.isclose(actual,value)


if __name__ == "__main__":
    build()
