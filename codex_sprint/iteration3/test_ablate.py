"""Small checks of train/query separation and controlled block removal."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from sklearn.preprocessing import normalize
from ablate import blocks, concatenate, transform, load_config, CONFIG, PREV


class Blocks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.dino, ksub = [tuple(normalize(rng.normal(size=(n, 6)).astype("f")) for n in (30, 7))
                           for _ in range(2)]
        self.base = concatenate(self.dino, ksub)
        self.y = np.arange(30) % 3
        self.coarse = np.eye(3, dtype="f")[self.y]
        self.targets = (np.eye(9, dtype="f")[np.arange(30) % 9],
                        np.column_stack([self.coarse, np.eye(6, dtype="f")[np.arange(30) % 6]]))
        self.params = load_config(PREV / "configs/experiment.yaml")["head"]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_blocks(self):
        joint = transform(self.dino, self.base, self.targets, self.y, 0, self.params, "joint")
        for arm in load_config(CONFIG)["groups"]["blocks"]:
            pair = blocks(arm, self.base, self.dino, self.targets, self.coarse, self.params, 0, self.folder)
            for a, b in zip(pair, joint):
                np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1., atol=1e-6)
                np.testing.assert_allclose(normalize(a[:, :15]), normalize(b[:, :15]), atol=1e-6)
                if arm == "random_width":
                    self.assertEqual(a.shape, b.shape)
                if arm == "tree_only":
                    np.testing.assert_allclose(normalize(a[:, 15:]), normalize(b[:, 15:24]), atol=1e-6)
                if arm == "prototype_only":
                    np.testing.assert_allclose(normalize(a[:, 15:]), normalize(b[:, 24:]), atol=1e-6)

    def test_no_query_in_fit(self):
        for arm in load_config(CONFIG)["groups"]["blocks"]:
            def fit(sign):
                b = self.base[0], sign*self.base[1]
                d = self.dino[0], sign*self.dino[1]
                return blocks(arm, b, d, self.targets, self.coarse, self.params, 0, self.folder)[0]
            np.testing.assert_array_equal(fit(1), fit(-1))


if __name__ == "__main__":
    unittest.main()
