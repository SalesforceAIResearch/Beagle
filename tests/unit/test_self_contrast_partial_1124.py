"""R54 (ported): with no pass anywhere, the pass side is the best PARTIAL earlier-child sample, if
it is at least 0.10 above the parent mean and above every parent sample (R54-2)."""
from __future__ import annotations

from tests.unit.test_self_contrast_1123 import _heads
from tests.unit.test_self_contrast_child_pass_1124 import _pipe

PARENT_SPREAD = {"075": [0.35, 0.35, 0.35, 0.35, 0.47]}          # mean 0.374, max 0.47


def test_partial_child_sample_is_paired_and_labelled(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.37] * 5}, child_scores={"075": [0.40, 0.61, 0.50, 0.0, 0.2]})
    block = p._self_contrast_trace_block()
    assert ("#### contrast task 075 PASSED sample 075__s1 PARTIAL improvement (score 0.61, parent mean 0.37) "
            "from earlier child child6c9 (not the parent)") in block
    assert _heads(block) == [("075", "075__s1", True), ("075", "075__s0", False)]
    assert [(x["source"], x["partial"]) for x in p._self_contrast_pieces] == [("child:child6c9", True),
                                                                               ("parent", False)]


def test_a_child_below_parent_mean_plus_0_10_is_not_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.37] * 5}, child_scores={"075": [0.45, 0.46, 0.0]})
    assert p._self_contrast_trace_block() == ""


def test_a_real_pass_still_wins_over_a_partial(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.37] * 5}, child_scores={"075": [1.0, 0.9]})
    block = p._self_contrast_trace_block()
    assert "PARTIAL" not in block and "from earlier child child6c9" in block


def test_a_partial_inside_the_parent_spread_is_not_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores=PARENT_SPREAD, child_scores={"075": [0.45, 0.2]})
    assert p._self_contrast_trace_block() == ""


def test_a_partial_above_the_mean_margin_but_not_above_the_parent_max_is_not_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.2, 0.2, 0.2, 0.2, 0.6]}, child_scores={"075": [0.55]})
    assert p._self_contrast_trace_block() == ""


def test_a_partial_above_every_parent_sample_is_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores=PARENT_SPREAD, child_scores={"075": [0.45, 0.61]})
    assert "PARTIAL improvement (score 0.61, parent mean 0.37)" in p._self_contrast_trace_block()
