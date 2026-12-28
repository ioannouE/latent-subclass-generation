"""Validation metrics only. No fine labels leave this module."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from lsgen.data.labels import load_labels
from lsgen.eval.representation import (deltas_per_make, hungarian_correct, knn_correct,
                                       r4_metric, recall1_correct, trace_cov)


def metadata(data, labels, ids):
    return load_labels(data["derived_root"], data["data_root"], labels).loc[ids]


def coarse(data, labels, ids):
    return metadata(data, labels, ids).make_id.to_numpy()


def score(data, labels, ids, x, q, train, val, pred, counts):
    fine = metadata(data, labels, ids).fine_id.to_numpy()
    geometry = deltas_per_make(q, val, fine).set_index("make_id")
    variation = r4_metric(q, fine)
    coarse_ok = knn_correct(x, train, q, val)
    for c, row in geometry.iterrows():
        i = np.flatnonzero(val == c)
        y, p = fine[i], pred[i]
        hits = hungarian_correct(y, p)
        recall = np.array([hits[y == f].mean() for f in np.unique(y)])
        yield dict(make_id=c, k=counts[c], k_error=abs(counts[c] - len(recall)),
                   occupied=len(np.unique(p)), acc=hits.mean(), coverage=(recall >= .5).mean(),
                   macro_recall=recall.mean(), ari=adjusted_rand_score(y, p),
                   nmi=normalized_mutual_info_score(y, p), coarse=coarse_ok[i].mean(),
                   recall1=recall1_correct(q[i], y).mean(), d01=row.d0 / row.d1,
                   d12=row.d1 / row.d2, spread=trace_cov(q[i]), **variation(i))


def detail(data, labels, ids, train, val, pred, x, q):
    """Extra retrieval and diversity checks. Only called after prediction."""
    import pandas as pd
    train_y, y = [metadata(data, labels, names).fine_id.to_numpy() for names in ids]
    rows = []
    for c in np.unique(val):
        i = np.flatnonzero(val == c)
        j = np.flatnonzero(train == c)
        sims = q[i] @ x[j].T
        correct = train_y[j[sims.argmax(1)]] == y[i]
        # Average precision over all training images in this coarse class.
        same = train_y[j[np.argsort(-sims)]] == y[i, None]
        ap = (same * (same.cumsum(1) / np.arange(1, len(j)+1))).sum(1) / same.sum(1)
        hits = hungarian_correct(y[i], pred[i])
        rows.append(pd.DataFrame(dict(make_id=c, id=np.array(ids[1])[i], fine=y[i], pred=pred[i],
                                      hit=hits.astype(int), retrieval=correct.astype(int), ap=ap)))
    return pd.concat(rows)


def probe(data, labels, ids, train, val, x, q, workers):
    """Within-coarse fine logistic probe, strictly downstream of the frozen fit."""
    from joblib import Parallel, delayed
    from lsgen.eval.representation import probe_correct
    target, y = [metadata(data, labels, names).fine_id.to_numpy() for names in ids]
    classes = np.unique(train)
    ok = Parallel(n_jobs=workers)(
        delayed(probe_correct)(x[train == c], target[train == c], q[val == c], y[val == c])
        for c in classes)
    return [dict(make_id=c, probe=a.mean()) for c, a in zip(classes, ok)]
