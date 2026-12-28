"""Combine complete three-seed test runs with existing representation reports."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OUT = ROOT / 'results/summary_test'
DATA = {'maskcon_new': ('Cars', 256, 8), 'cifar100': ('CIFAR-100', 32, 20),
        'breeds_living17': ('Living-17', 224, 17), 'breeds_entity30': ('Entity-30', 224, 30)}
NAMES = dict(dino='DINOv3-L', pooled='KSub pooled', pooled_concat='Concat pooled',
             pooled_joint='Joint pooled', ward='KSub Ward', ward_concat='Concat Ward',
             ward_joint='Joint Ward', conditional='Conditional', shuffled='Shuffled')
EXTERNAL = {'clip_l':'CLIP-L','dinov3_base':'DINOv3-B', 'dinov3_large':'DINOv3-L archive',
            'lejepa_large':'LeJEPA-L', 'supcon':'SupCon','simclr':'SimCLR',
            'supcon_simclr':'SupCon + SimCLR','maskcon':'MaskCon','falcon':'FALCON*',
            'george':'GEORGE†','scgm':'SCGM*','scgm_large':'SCGM-L*',
            'scgm_large_backbone':'SCGM-L backbone*','falcon_large':'FALCON-L*',
            'george_large':'GEORGE-L†','falcon_frozen_large':'Frozen FALCON*',
            'george_frozen_large':'Frozen GEORGE†', 'ksub_a2f_lejepa_large_pool':'LeJEPA + KSub'}
for variant in ['g05_s05_v05','g05_s05_v1','g05_s0_v1']:
    EXTERNAL['geosub_geo_sub_km50_'+variant+'_large'] = 'GeoSub km50 '+variant
cols = ['coarse','recall1','acc_oracle','d01','d12','var_ratio','pr_subclass','ari_seeds','ari_boot']
titles = ['R1 kNN','R2 R@1','R2 ACC*','R3 0/1','R3 1/2','R4 var','R4 rank','R5 seeds','R5 boot']


def archived(dataset, size):
    cars = dataset == 'maskcon_new'
    base = REPO/'reports' if cars else REPO/'reports'/dataset
    for folder in ['repr_maskcon_new' if cars else 'repr','frozen_baselines',
                   'ksub_maskcon_new_lejepa_pool_test' if cars else 'ksub_lejepa_pool_test']:
        for path in sorted((base/folder).glob(f'*_{size}')):
            key = path.name.rsplit('_', 1)[0].replace('_bodytype_new','')
            match = re.search(r'_s(\d+)(?=_backbone|$)', key)
            key = re.sub(r'_s\d+(?=_backbone|$)', '', key)
            if key not in EXTERNAL or (folder.startswith('ksub') and not key.startswith('ksub')):
                continue
            if not (path/'r5.csv').exists():
                continue
            row = {}
            for file in ['r1','r2_within_make','r2_oracle','r3','r4']:
                df = pd.read_csv(path/f'{file}.csv')
                row.update(df[df.group == 'macro'].set_index('metric')['mean'].to_dict())
            r5 = pd.read_csv(path/'r5.csv').set_index('make_id').loc['macro']
            vals = [row[k] for k in ['knn_make','recall1','acc','d0/d1','d1/d2','var_ratio','pr_subclass']]
            yield dict(zip(cols, vals+[r5.ari_seeds,r5.ari_boot]), method=EXTERNAL[key],
                       seed=int(match[1]) if match else 0, source=str(path.relative_to(REPO)))


def assemble():
    rows, differences = [], []
    for dataset, (name,size,n) in DATA.items():
        raw = pd.concat([pd.read_csv(ROOT/f'results/{dataset}/s{s}/r15.csv') for s in range(3)])
        assert raw.groupby(['method','seed']).size().eq(n).all() and len(raw)==27*n
        assert (raw.recall_check-raw.recall1).abs().max() < 1e-5
        original = pd.concat([pd.read_csv(ROOT/f'results/{dataset}/s{s}/test/scores.csv') for s in range(3)])
        key = ['method','seed','make_id']
        pd.testing.assert_frame_equal(original.sort_values(key).reset_index(drop=True),
                                      raw[original.columns].sort_values(key).reset_index(drop=True))
        raw['method'] = raw.method.map(NAMES)
        raw['source'] = 'codex_sprint/iteration2/results/'+dataset+'/s'+raw.seed.astype(str)+'/r15.csv'
        a = raw.groupby(['method','seed','source'],sort=False)[cols+['acc','ap','coverage']].mean().reset_index()
        rows.append(pd.concat([a,pd.DataFrame(archived(dataset,size))]).assign(dataset=name))
        rng = np.random.default_rng(42)
        indices = rng.integers(n,size=(10000,n))
        for metric in cols+['acc','ap','coverage']:
            table = raw.pivot_table(index='make_id',columns='method',values=metric)
            for ref in ['DINOv3-L','Joint pooled','Joint Ward','Concat Ward','Shuffled']:
                delta = (table.Conditional-table[ref]).to_numpy()
                lo,hi = np.quantile(delta[indices].mean(1),[.025,.975])
                differences.append(dict(dataset=name,baseline=ref,metric=metric,delta=delta.mean(),low=lo,high=hi))
    df = pd.concat(rows)
    assert not df.duplicated(['dataset','method','seed']).any()
    df.to_csv(OUT/'r15_seeds.csv',index=False)
    pd.DataFrame(differences).to_csv(OUT/'r15_paired.csv',index=False)
    return df


if __name__ == '__main__':
    df = assemble()
    text = ['# Test representation metrics across four datasets','',
            'Means over coarse classes, then runs. R1 is coarse 20-NN accuracy. R2 is within-parent test Recall@1 and oracle-K PCA-50 clustering accuracy. Both and R1 use percentages. R3 lists squared-distance ratios Δ0/Δ1 and Δ1/Δ2 (lower is better). R4 lists within-subclass variance fraction and participation ratio. Read these alongside R3 because high variance alone can reflect weak separation. R5 is oracle-K clustering stability by pairwise ARI across three clustering seeds and mean ARI against 20 bootstrap fits. Higher is better for R1, R2 and R5.',
            '', 'An asterisk on a method indicates use of fine counts, a dagger a count-informed search bound. Archived methods differ in backbone, augmentation and seed count. Their rows are contextual comparisons. The shared Ward readout ACC in the first table per dataset uses train centroids and unknown K. It differs from R2 ACC*, which reclusters test features given true K. No fine labels enter the sprint representation fit.',
            '', 'See [per-run metrics and source paths](r15_seeds.csv) and [Conditional minus baseline](r15_paired.csv). Intervals use 10,000 paired coarse-class bootstrap samples after averaging training seeds, without multiplicity adjustment. DINO is fixed across all three runs. R5 seeds refer to k-means initializations, not encoder runs.']
    text += ['', '## Four-dataset comparison', '',
             'Each dataset has equal weight. Only methods with results on all four datasets appear here. Rank depends on sample size, so use the dataset tables to assess collapse. LeJEPA + KSub uses the fixed seed-0 LeJEPA backbone with three KSub seeds. The selected R1–R5 measures omit linear probes and the silhouette sweep.', '']
    macro = df.groupby(['method','dataset'])[cols].mean()
    full = macro.groupby(level=0).size().eq(4)
    avg = macro.groupby(level=0).mean().loc[full].drop('DINOv3-L archive')
    avg[cols[:3]] *= 100
    avg.columns = titles
    text.append(avg.reset_index().to_markdown(index=False,floatfmt='.3f'))
    text += ['', '## Conditional gains in percentage points', '',
             'Each cell shows the mean difference and its paired 95% interval. Ward ACC and mAP use the train gallery. R5 boot uses true K on the test set. Conditional improves mAP and bootstrap stability over DINO on every dataset. The accuracy intervals against DINO include zero on CIFAR-100 and Living-17. Joint pooled remains competitive, particularly on Cars and CIFAR-100. Conditional has lower effective rank than DINO on Living-17, so these results do not establish universal preservation of within-subclass diversity.', '']
    diffs = pd.read_csv(OUT/'r15_paired.csv')
    diffs = diffs[diffs.baseline.isin(['DINOv3-L','Joint pooled','Joint Ward'])]
    diffs['interval'] = [f'{100*r.delta:+.2f} [{100*r.low:+.2f}, {100*r.high:+.2f}]' for r in diffs.itertuples()]
    table = diffs.pivot(index=['dataset','baseline'], columns='metric', values='interval')
    text.append(table[['acc','ap','ari_boot']].rename(columns={'acc':'Ward ACC','ap':'mAP','ari_boot':'R5 boot × 100'}).reset_index().to_markdown(index=False))
    text += ['', '## Published methods and sprint results', '',
             'R2 oracle accuracy (%) by dataset. Dashes indicate missing results. These are local implementations. The true K is supplied to the evaluator for all methods in this table. Different encoder sizes and seed counts limit claims about method superiority.', '']
    order = ['SimCLR','SupCon','SupCon + SimCLR','MaskCon','FALCON*','FALCON-L*','GEORGE†','GEORGE-L†',
             'SCGM-L backbone*','LeJEPA + KSub','DINOv3-L','KSub pooled','Concat pooled','Joint pooled','Joint Ward','Conditional']
    datasets = [v[0] for v in DATA.values()]
    view = macro.acc_oracle.unstack().reindex(index=order,columns=datasets)*100
    text.append(view.round(3).reset_index().fillna('—').to_markdown(index=False,floatfmt='.3f'))
    text += ['', '### Shared three-dataset results', '',
             'Equal weight for Cars, CIFAR-100 and Living-17 after averaging seeds within each dataset. Entity-30 lacks most external methods. Large variants without all three datasets are omitted.', '']
    shared = macro.reset_index()
    shared = shared[shared.dataset.isin(datasets[:3]) & shared.method.isin(order)]
    shared = shared.groupby('method').filter(lambda g: len(g)==3).groupby('method')[cols].mean()
    shared = shared.loc[[m for m in order if m in shared.index]]
    shared[cols[:3]] *= 100
    shared.columns = titles
    text.append(shared.reset_index().to_markdown(index=False,floatfmt='.3f'))
    for name,_,_ in DATA.values():
        sub = df[df.dataset==name]
        text += ['',f'## {name}']
        for internal in [True,False]:
            t = sub[sub.method.isin(NAMES.values()) == internal]
            keys = cols+(['acc','ap','coverage'] if internal else [])
            agg = t.groupby('method')[keys].mean()
            if internal:
                agg = agg.loc[list(NAMES.values())]
            for k in ['coarse','recall1','acc_oracle','acc','ap','coverage']:
                if k in agg:
                    agg[k] *= 100
            agg.columns = titles+(['Ward ACC %','mAP %','Coverage %'] if internal else [])
            agg.insert(0,'Runs',t.groupby('method').size())
            text += ['', '### Matched experiments' if internal else '### Archived test reports','',
                     agg.reset_index().to_markdown(index=False,floatfmt='.3f')]
    text += ['', '## Reproduction', '', 'From the repository root run `sbatch codex_sprint/iteration2/stability_test.sh`. Once all 12 tasks finish run `python codex_sprint/iteration2/compare_r15.py` in the diffusion environment. The script reuses test scores, computes oracle R2 and R5 with lsgen.eval.representation and checks reconstructed Recall@1 against the saved runs.']
    (OUT/'R1_R5.md').write_text('\n'.join(text)+'\n')
