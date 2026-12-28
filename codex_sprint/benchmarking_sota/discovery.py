"""Fit each parent separately. Query images never participate in discovery."""
import numpy as np
from sklearn.cluster import HDBSCAN


def discover(method, x, q, seed, params):
    noise = 0
    if method == "george":
        from train_george import UMAPReducer, AutoKMixtureModel
        reducer = UMAPReducer(n_components=params["dimensions"], random_state=seed).fit(x)
        model = AutoKMixtureModel("gmm", min(params["max_k"], len(x)-1), seed=seed, search=True)
        z = reducer.transform(x)
        try:
            model.fit(z)
        except ValueError as exc:
            if "ill-defined empirical covariance" not in str(exc):
                raise
            print("GEORGE retry in float64 for covariance stability", z.shape, flush=True)
            model.fit(z.astype(np.float64))
        return model.predict(reducer.transform(q)), model.n_clusters, noise
    if method == "deepdpm":
        from run_deepdpm import cluster, EXTERNAL
        result = cluster(dict(train=x, query=q), min(len(x), params["dim"]), seed, EXTERNAL)
        return result["query"], len(np.unique(result["train"])), noise
    if method == "leiden":
        from lsgen.eval.clustering import leiden_fit
        labels = leiden_fit(x, seed=seed, **params)
    elif method == "hdbscan":
        labels = HDBSCAN(**params).fit_predict(x)
        noise = int((labels < 0).sum())
        if noise == len(x):
            return np.zeros(len(q), int), 1, noise
    else:
        raise ValueError(method)
    keep = labels >= 0
    return labels[keep][(q @ x[keep].T).argmax(1)], len(np.unique(labels[keep])), noise
