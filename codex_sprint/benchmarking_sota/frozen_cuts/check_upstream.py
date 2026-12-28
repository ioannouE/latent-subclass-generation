"""Numerical parity check against the pinned 128-D implementation on synthetic groups."""
import numpy as np
from sklearn.preprocessing import normalize
from utils.utils import new_new_entropy_counter
from merge_rule import length, merge_path

z = normalize(np.random.default_rng(42).standard_normal((300, 128)).astype("f"))
labels = np.repeat(np.arange(4), [24, 28, 98, 150])
ref = new_new_entropy_counter(np.full((4, 4), -1.), z, labels.tolist())
groups = [z[labels == i].astype(float) for i in range(4)]
costs = [length(g) for g in groups]
for i, j in zip(*np.triu_indices(4, 1)):
    info = costs[i] + costs[j] - length(np.vstack([groups[i], groups[j]]))
    np.testing.assert_allclose(info/costs[i], 1/ref[i, j], atol=2e-6)
path, _ = merge_path(z, labels, 2.)
np.testing.assert_allclose(path[0][2], max(1/ref[np.triu_indices(4, 1)]), atol=2e-6)
print("All six pair scores and first merge agree with upstream")
