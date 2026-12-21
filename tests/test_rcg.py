"""RCG wrapper (lsgen/methods/gen/rcg.py): fixed-length epochs and the RDM checkpoint rule."""
from lsgen.methods.gen.rcg import choose_budget, repeat_to


def test_epoch_has_exactly_n_images_and_every_image_about_equally_often():
    epoch = repeat_to(["a", "b", "c"], 8)
    assert len(epoch) == 8 and [epoch.count(i) for i in "abc"] == [3, 3, 2]
    assert repeat_to(["a", "b", "c"], 2) == ["a", "b"]


def test_budget_stops_at_the_plateau_or_before_copying():
    assert choose_budget([1.0, 0.5, 0.48, 0.1], [0, 0, 0, 0], max_copies=0.1) == 1   # 4% gain at the next checkpoint
    assert choose_budget([1.0, 0.5, 0.2], [0, 0, 0], max_copies=0.1) == 2            # still improving at the end
    assert choose_budget([1.0, 0.5, 0.2], [0, 0.05, 0.3], max_copies=0.1) == 1       # the last one before copying
    assert choose_budget([1.0, 0.5, 0.2], [0.2, 0.3, 0.4], max_copies=0.1) == 0
