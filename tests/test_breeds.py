import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from lsgen.data.breeds import breeds_subclasses, build_hierarchy, center_crop, image_id, leaves_under, levels, parent_graph, read_shard
from lsgen.data.crops import png_bytes
from lsgen.data.labels import coarse_classes
from lsgen.utils import REPO_ROOT

#        root
#       /    \
#      A      B        A -> X -> {l1, l2, l3}: X is A's only child, so the pool starts below X
#      |     / \       B -> {l4, l5} and B -> C -> l5: l5 has two paths, its level is the longest (3)
#      X   l4   C
#     /|\        \
#   l1 l2 l3      l5      D -> l6 only: one class, dropped for n_sub = 2
EDGES = [("root", "A"), ("root", "B"), ("root", "D"), ("A", "X"), ("X", "l1"), ("X", "l2"), ("X", "l3"), ("B", "l4"), ("B", "l5"),
         ("B", "C"), ("C", "l5"), ("D", "l6"), ("Z", "unrelated")]
CLASSES = [(k, f"l{k + 1}", f"class {k + 1}") for k in range(6)]


def test_levels_use_longest_path_and_graph_keeps_only_ancestors():
    ch = parent_graph([w for _, w, _ in CLASSES], EDGES)
    assert "Z" not in ch
    d = levels(ch, "root")
    assert d["A"] == d["B"] == 1 and d["X"] == 2 and d["l4"] == 2 and d["l5"] == 3


def test_leaves_under_stops_at_classes():
    classes = CLASSES + [(6, "l7", "class 7")]  # l7 hangs below the class l4: not reached from B, reached from l4 itself
    ch = parent_graph([w for _, w, _ in classes], EDGES + [("l4", "l7")])
    leaf = {w for _, w, _ in classes}
    assert leaves_under(ch, leaf, "B") == {"l4", "l5"} and leaves_under(ch, leaf, "l4") == {"l4", "l7"}


def test_subclasses_follow_breeds_sampling():
    got = breeds_subclasses(CLASSES, EDGES, level=1, ancestor=None, n_sub=2, seed=2, root="root")
    rng = np.random.RandomState(2)  # one generator over the superclasses in sorted order
    want = {"A": list(rng.choice(["l1", "l2", "l3"], 2, replace=False)), "B": list(rng.choice(["l4", "l5", "l5"], 2, replace=False))}  # l5 twice (via B and via C), as breeds_helpers pools it
    assert got == want  # D has a single class and is dropped
    assert breeds_subclasses(CLASSES, EDGES, level=1, ancestor="B", n_sub=2, seed=2, root="root").keys() == {"B"}


@pytest.mark.parametrize("subset, n_super, k, first, last", [("living17", 17, 4, "salamander", "monkey"),
                                                              ("entity30", 30, 8, "serpentes", "fruit")])
def test_official_subsets(subset, n_super, k, first, last):
    """Superclasses of the BREEDS paper, in BREEDS' label order; every class once; half source, half target per superclass."""
    h = build_hierarchy(REPO_ROOT / "data" / "breeds", subset)
    names = h.groupby("make_id").make.first()
    assert len(h) == n_super * k and h.wnid.is_unique and (h.K_c == k).all()
    assert names.iloc[0] == first and names.iloc[-1] == last
    assert (h.groupby("make_id").domain.apply(lambda d: (d == "source").sum()) == k // 2).all()
    assert (h.class_id == np.arange(len(h))).all() and h.imagenet_label.is_monotonic_increasing


def test_committed_hierarchies_match_code():
    for subset in ("living17", "entity30"):
        path = REPO_ROOT / "data" / f"breeds_{subset}" / "hierarchy.csv"
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), build_hierarchy(REPO_ROOT / "data" / "breeds", subset), check_dtype=False)
            assert (coarse_classes(path.parent, f"breeds_{subset}").K_c == {"living17": 4, "entity30": 8}[subset]).all()


def test_center_crop_is_centred():
    """600 x 300, left half red / right half blue -> 512 x 256 -> centre 224: the colour edge is at column 112."""
    x = np.zeros((300, 600, 3), np.uint8)
    x[:, :300, 0], x[:, 300:, 2] = 255, 255
    c = np.asarray(center_crop(Image.fromarray(x), 256, 224))
    assert c.shape == (224, 224, 3)
    assert (c[:, :110, 0] == 255).all() and (c[:, 114:, 2] == 255).all()


def test_crop_png_has_no_icc_profile():
    """A JPEG's ICC profile would be copied into the PNG (one ImageNet profile is too large for PIL to read back)."""
    b = io.BytesIO()
    Image.new("RGB", (300, 300)).save(b, format="JPEG", icc_profile=b"x" * 1000)
    png = png_bytes(center_crop(Image.open(b), 256, 224))
    assert b"iCCP" not in png and "icc_profile" not in Image.open(io.BytesIO(png)).info


def test_image_id():
    assert image_id("ILSVRC2012_val_00000001_n01751748.JPEG", "n01751748") == "ILSVRC2012_val_00000001"
    assert image_id("n01440764_10026_n01440764.JPEG", "n01440764") == "n01440764_10026"
    assert image_id("n01440764_10026.JPEG", "n01440764") == "n01440764_10026"
    with pytest.raises(ValueError, match="does not match"):
        image_id("n01440764_10026.JPEG", "n01443537")


def test_read_shard_keeps_only_wanted_classes(tmp_path):
    def jpeg(v):
        b = io.BytesIO()
        Image.fromarray(np.full((300, 400, 3), v, np.uint8)).save(b, format="JPEG")
        return b.getvalue()
    t = pa.table({"image": [{"bytes": jpeg(10 * k), "path": f"n0000000{k}_{k}.JPEG"} for k in range(3)], "label": [0, 1, 2]})
    pq.write_table(t, tmp_path / "train-00000-of-00001.parquet")
    (tmp_path / "png").mkdir()
    _, rows = read_shard(tmp_path / "train-00000-of-00001.parquet", {0: "n00000000", 2: "n00000002"}, tmp_path / "png", 256, 224)
    assert [(r["id"], r["row"], r["imagenet_label"]) for r in rows] == [("n00000000_0", 0, 0), ("n00000002_2", 2, 2)]
    assert sorted(p.name for p in (tmp_path / "png").iterdir()) == ["n00000000_0.png", "n00000002_2.png"]
    assert Image.open(tmp_path / "png" / "n00000002_2.png").size == (224, 224)
