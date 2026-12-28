"""R5 and oracle R2 point estimates on the saved test maps. No retraining."""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from common import settings, inputs
from validate import features
from metrics.eval.score import metadata
from lsgen.eval.representation import cluster_space, r5_make, r2_metric, recall1_correct
from lsgen.methods.repr.ksub.model import head
from inference import project
from sklearn.preprocessing import normalize


def measure(c, x, fine):
    make = np.full(len(x), c)
    k = len(np.unique(fine))
    assert k >= 2
    z = cluster_space(x, make)
    metrics = r5_make(z, k)
    oracle = r2_metric(z, make, fine, {c: k})(np.arange(len(x)))
    return dict(make_id=c, ari_boot=np.mean(metrics['ari_boot']), ari_seeds=np.mean(metrics['ari_seeds']),
                acc_oracle=oracle['acc'], recall_check=recall1_correct(x, fine).mean())


def main(task):
    cfg, seed, _, recipe, data, out = settings(task)
    ids, x, y = inputs(data, recipe, 'test')
    f = metadata(data, recipe['labels'], ids).fine_id.to_numpy()
    size = recipe['crop'].split('_')[-1]
    pool = features(Path(data['derived_root']), f'ksub_a2f{recipe["tag"]}_s{seed}_{size}', 'test', ids)
    net = head(x.shape[1], recipe['hidden'])
    net.load_state_dict(torch.load(out/'head.pt', map_location='cpu', weights_only=True)['head'])
    net.eval()
    with torch.no_grad():
        ward = torch.cat([net(b) for b in torch.from_numpy(x).split(2048)]).numpy()
    raw = pd.read_csv(out/'test/scores.csv')
    rows = []
    for m in ['conditional', 'pooled_joint', 'ward_joint', 'ward_concat', 'pooled_concat',
              'ward', 'pooled', 'dino', 'shuffled']:
        a = pool if m.startswith('pooled') else ward
        if m in ('ward','pooled','dino'):
            z = x if m == 'dino' else a
        elif m.endswith('concat'):
            z = normalize(np.column_stack([x, a]))
        else:
            z = project(x, a, out/'test'/f'{m}_maps.npz')
        result = Parallel(n_jobs=int(os.environ['SLURM_CPUS_PER_TASK']), prefer='threads')(
            delayed(measure)(c, z[y == c], f[y == c]) for c in np.unique(y))
        t = raw[raw.method == m].merge(pd.DataFrame(result), validate='one_to_one', on='make_id')
        assert len(t) == len(result)
        print(m, t.ari_boot.mean(), (t.recall_check-t.recall1).abs().max())
        rows.append(t)
        pd.concat(rows).to_csv(out/'r15.csv', index=False)


if __name__ == '__main__':
    main(int(sys.argv[1]))
