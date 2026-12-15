"""Pass rate and mean partial per task (ported from osworld-v2; since R29 the mean is the gate)."""
from __future__ import annotations

from beagle.algorithms.darwinx.vendor.evolve.gate_units import pass_and_partial, units_from_scores
from tests.unit import task_mean_support as s


def test_partial_credit_is_not_a_pass() -> None:
    child_pass, child_mean = pass_and_partial([0.7575757575757576])
    parent_pass, parent_mean = pass_and_partial([1.0, 0.0])
    assert child_pass == 0.0 and abs(child_mean - 0.7575757575757576) < 1e-12
    assert parent_pass == 0.5 and parent_mean == 0.5
    assert child_mean > parent_pass and child_pass < parent_pass


def test_threshold_is_strictly_above_0_99() -> None:
    assert pass_and_partial([0.995]) == (1.0, 0.995)
    assert pass_and_partial([0.99]) == (0.0, 0.99)


def test_mixed_k_is_a_fraction_and_a_mean() -> None:
    passed, mean = pass_and_partial([1.0, 0.5, 0.2])
    assert abs(passed - 1 / 3) < 1e-12 and abs(mean - 1.7 / 3) < 1e-12
    assert pass_and_partial([0.5, 0.8]) == (0.0, 0.65)


def test_units_come_from_the_hook_samples_not_the_raw_mean(tmp_path) -> None:
    """The scores come through EvolveHooks.sample_scores (here a result.txt-per-sample fake)."""
    s.job(tmp_path / "child", {"029": [0.758]})
    s.job(tmp_path / "parent", {"029": [1.0, 0.0]})
    hooks = s.FakeHooks()
    child_rates, child_means = units_from_scores(hooks.sample_scores(tmp_path / "child"))
    parent_rates, parent_means = units_from_scores(hooks.sample_scores(tmp_path / "parent"))
    assert child_rates["029"] == 0.0 and abs(child_means["029"] - 0.758) < 1e-12
    assert parent_rates["029"] == 0.5 and parent_means["029"] == 0.5


def test_units_skip_a_task_without_samples() -> None:
    assert units_from_scores({"a": [], "b": [1.0]}) == ({"b": 1.0}, {"b": 1.0})
