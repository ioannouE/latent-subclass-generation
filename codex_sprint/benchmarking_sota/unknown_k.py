"""Consolidate held-out discovery scores without using oracle cuts."""
import hashlib
import json

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from compare_r15 import ROOT, DATA, HEADS, DISC, add_sheet

OUT = ROOT / "comparison"
KEY = ["dataset", "seed", "make_id"]
MET = ["acc","coverage","ari","nmi","k","k_error","exact","occupied","macro_recall"]
SHARED = {"pooled_joint":"Joint pooled","ward_joint":"Joint Ward","conditional":"Conditional (Ward)",
          "pooled_concat":"DINO + KSub","pooled":"KSub pooled","dino":"DINOv3-L",
          **{k:v+" head" for k,v in HEADS.items()}, "image":"BuCSFR ResNet-50",
          "phase3":"Conditional (pooled, 3A)","tree_only":"Tree only (3A)","prototype_only":"Prototype only (3A)"}
COUNTS = dict.fromkeys(SHARED,"Ward")
COUNTS.update(bucsfr_own="Teacher",falcon_own="Ward total",george_own="Silhouette",deepdpm_own="DeepDPM",
              leiden_own="Leiden",hdbscan_own="HDBSCAN",merge="Threshold",init="Pooled",soft="Pooled",search="Ward")
NAMES = {**SHARED,**DISC,"merge":"BuCSFR merge (DINO)","init":"KSub init (DINO)",
         "soft":"KSub soft (DINO)","search":"Sprint search (DINO)"}
NOTES = [
    "Held-out test means over parents, then seeds 0–2. SD is across seed means. Previously inspected test sets make comparisons exploratory. No true K was supplied to these fits.",
    "ACC uses Hungarian matching within each parent. Coverage counts subclasses with at least half their examples matched. Recall averages subclass recall. ARI and NMI measure partition agreement.",
    "K is the mean number of clusters selected per parent. MAE averages absolute count error before pooling. Exact is the percentage of parent-seed counts correct. Used counts clusters occupied on test.",
    "Ward rows share train-estimated counts. Joint pooled and Joint Ward differ in training. Phase 3A uses pooled KSub. Sprint search is a frozen-feature component, separate from Joint.",
    "Heads are Phase B DINO adaptations. BuCSFR prototypes use teacher assignments. The frozen merge uses a nested threshold cut. Both have initialization priors, and BREEDS inherits CIFAR settings.",
    "BuCSFR ResNet-50 uses image training and the shared Ward readout. Its native hierarchy is not scored here. Only complete verified three-seed sets are included.",
    "FALCON uses the sum of Ward estimates and allocates outputs to parents. GEORGE uses the clustering stage. Graph and density methods transfer labels from training neighbors.",
    "Intervals compare Joint pooled minus each alternative in ACC points using 10,000 paired parent resamples after seed averaging. They are unadjusted and do not capture training-seed uncertainty."
]


def collect():
    def read(path):
        return pd.read_csv(path).assign(source=str(path.relative_to(ROOT.parents[1])))
    phase = read(ROOT/"results/classes.csv")
    root = ROOT.parent/"iteration3/test_results"
    latest = pd.concat([read(p).assign(dataset=p.parents[2].name) for p in root.glob("*/s*/*/scores.csv")])
    latest = latest[latest.method.isin(["conditional","tree_only","prototype_only"])].replace({"method":{"conditional":"phase3"}})
    frames = [phase,latest]
    for tag in DATA:
        folders = [ROOT/"original_bucsfr/runs"/tag/f"s{s}" for s in range(3)]
        complete = all((p/"verified.json").exists() for p in folders)
        for s,folder in enumerate(folders):
            base = read(ROOT.parent/f"iteration2/results/{tag}/s{s}/test/scores.csv")
            frames.append(base[base.method.isin(["conditional","pooled"])].assign(dataset=tag))
            if complete:
                path = folder/"classes.csv"
                assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((folder/"verified.json").read_text())["hashes"]["classes.csv"]
                image = read(path)
                frames.append(image[image.method=="BuCSFR ResNet-50"].assign(method="image"))
    cuts = read(ROOT/"frozen_cuts/results/classes.csv").query("dim == 1024 and split == 'test'")
    for count,place,name in [("threshold","bucsfr","merge"),("pooled","ksub_init","init"),
                             ("pooled","ksub_soft","soft"),("persistent","sprint_search","search")]:
        part = cuts[(cuts["count"]==count)&(cuts.placement==place)]
        frames.append(part.assign(method=name,k_error=part.k_mae))
    truth = cuts[KEY+["true_k"]].drop_duplicates()
    table = pd.concat(frames,ignore_index=True)[KEY+["method","source"]+MET[:6]+MET[7:]]
    table = table.merge(truth,on=KEY,how="left",validate="many_to_one")
    table["exact"] = (table.k==table.true_k).astype(int)
    assert not table.duplicated(KEY+["method"]).any()
    assert np.isfinite(table[MET]).all().all()
    np.testing.assert_array_equal(table.k_error,(table.k-table.true_k).abs())
    for tag,(_,n) in DATA.items():
        subset = table[table.dataset==tag]
        assert set(NAMES)-{"image"} <= set(subset.method) <= set(NAMES)
        ks = subset.pivot(index=["seed","make_id"],columns="method",values="k")
        assert len(ks)==3*n and set(ks.index.levels[0])=={0,1,2} and ks.notna().all().all()
        assert ks[[m for m in ks if COUNTS[m]=="Ward"]].eq(ks.dino,axis=0).all().all()
    table["count_source"] = table.method.map(COUNTS)
    return table


def build():
    OUT.mkdir(exist_ok=True)
    table = collect()
    seeds = table.groupby(["dataset","method","seed","count_source","source"])[MET+["true_k"]].mean().reset_index()
    mean = seeds.groupby(["dataset","method"])[MET+["true_k"]].mean()
    mean["sd"] = seeds.groupby(["dataset","method"]).acc.std()
    summary = pd.read_csv(ROOT.parent/"iteration3/test_results/summary.csv")
    summary = summary[summary.method.isin(["tree_only","prototype_only","conditional","pooled","dino","pooled_concat","pooled_joint"])].replace({"method":{"conditional":"phase3"}}).set_index(["dataset","method"])
    check = ["acc","coverage","ari","nmi","k","k_error","occupied"]
    np.testing.assert_allclose(mean.loc[summary.index,check],summary[check],atol=1e-10)
    old = pd.read_csv(ROOT/"results/summary.csv").set_index(["dataset","method"])
    np.testing.assert_allclose(mean.loc[old.index,MET[:4]],old[MET[:4]],atol=1e-10)
    book = Workbook()
    guide = book.active
    guide.title = "Guide"
    guide.column_dimensions["A"].width = 110
    for i,note in enumerate(NOTES,1):
        cell = guide.cell(i,1,note)
        cell.font = Font(color="17344E")
        cell.alignment = Alignment(wrap_text=True,vertical="center")
        guide.row_dimensions[i].height=52
    lines = ["# Unknown-K discovery on held-out images","",*[s+"\n" for s in NOTES],
             "[Paired intervals](unknown_k_paired.csv) · [Per-seed sources](unknown_k_seeds.csv) · [Shared protocol](../README.md)",""]
    rng = np.random.default_rng(42)
    pairs=[]
    for tag,(label,n) in DATA.items():
        sub = mean.loc[tag]
        cols = ["acc","sd","coverage","ari","nmi","k","k_error","exact","occupied","macro_recall"]
        view = sub.loc[[m for m in NAMES if m in sub.index],cols].copy()
        for c in ["acc","sd","coverage","exact","macro_recall"]:
            view[c] *= 100
        view.insert(0,"K source",view.index.map(COUNTS))
        view.index = view.index.map(NAMES)
        view = view.reset_index()
        view.columns = ["Method","K source","ACC %","SD (pp)","Cover %","ARI","NMI","K","K MAE","Exact %","Used","Recall %"]
        title = f"{label} · mean true K {sub.true_k.iloc[0]:.2f} per parent"
        add_sheet(book,label,[(title,view)])
        ws=book[label]
        ws.freeze_panes="C3"
        ws.auto_filter.ref=f"A2:L{len(view)+2}"
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation="landscape"
        ws.page_setup.fitToWidth=ws.page_setup.fitToHeight=1
        lines += ["## "+title,"","| "+" | ".join(view.columns)+" |","|:---|:---|"+"---:|"*10]
        for row in view.values:
            lines.append("| "+" | ".join(list(row[:2])+[f"{v:.3f}" for v in row[2:]])+" |")
        lines.append("")
        acc = table[table.dataset==tag].pivot_table(index="make_id",columns="method",values="acc")
        draws = rng.integers(n,size=(10000,n))
        for m in acc:
            if m=="pooled_joint":
                continue
            delta = 100*(acc.pooled_joint-acc[m]).to_numpy()
            low,high = np.quantile(delta[draws].mean(1),[.025,.975])
            pairs.append(dict(dataset=label,reference="Joint pooled",comparator=NAMES[m],delta_pp=delta.mean(),low=low,high=high))
    for name,frame in [("classes",table),("seeds",seeds),("means",mean.reset_index())]:
        frame["label"]=frame.method.map(NAMES)
        frame["count_source"]=frame.method.map(COUNTS)
        frame.to_csv(OUT/f"unknown_k_{name}.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"unknown_k_paired.csv",index=False)
    (OUT/"UNKNOWN_K.md").write_text("\n".join(lines))
    path = OUT/"unknown_k.xlsx"
    book.save(path)
    saved=load_workbook(path)
    for tag,(label,_) in DATA.items():
        for row in saved[label].iter_rows(min_row=3,values_only=True):
            m = next(k for k,v in NAMES.items() if v==row[0])
            np.testing.assert_allclose(row[2:],mean.loc[(tag,m),cols].values*[100,100,100,1,1,1,1,100,1,100])
    print(len(table),len(seeds),len(mean),len(pairs))


if __name__ == "__main__":
    build()
