"""Estimate a shared image count from persistent branches, without a tree cut."""
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA


def branches(x, mode):
    if mode == "pca":
        x = PCA(50, random_state=0).fit_transform(x)
    n = len(x)
    tree = linkage(pdist(x), method="ward")
    death = np.zeros(2*n-1)
    death[tree[:, :2].astype(int).ravel()] = np.repeat(tree[:, 2], 2)
    birth, size = tree[:-1, 2:].T
    # Relative lifetime with respect to the height at which a group appears.
    lifetime = np.log(death[n:-1].clip(1e-8) / birth.clip(1e-8))
    return size, lifetime


def mass_mode(forest, width=.12, power=2):
    sizes = np.concatenate([s for s, _ in forest])
    weights = np.concatenate([s * t**power / (s * t**power).sum() for s, t in forest])
    grid = np.geomspace(2, sizes.max(), 512)
    density = np.array([weights @ np.exp(-.5 * (np.log(sizes / m) / width)**2) for m in grid])
    return grid[density.argmax()]


def infer(x, train, mode="full", width=.12, power=2):
    groups = {c: x[train == c] for c in np.unique(train)}
    forest = [branches(z, mode) for z in groups.values()]
    mass = mass_mode(forest, width, power)
    counts = {c: max(1, round(len(z) / mass)) for c, z in groups.items()}
    return mass, counts
