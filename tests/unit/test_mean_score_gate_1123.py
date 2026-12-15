"""R29 (gate_basis: task_mean): gate and keep on per-task mean score; binary pass is reporting only."""
from __future__ import annotations

import itertools
import logging
from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx.vendor.evolve import gate_units as gu
from tests.unit import task_mean_support as s

pipeline = s.pipeline


def _mean(values):
    return gu.pass_and_partial(values)[1]


# --- the rules ---------------------------------------------------------------------------

def test_zero_of_five_both_sides_with_mean_up_satisfies_at_least_one() -> None:
    child, parent = [0.7] * 5, [0.3] * 5
    assert gu.pass_and_partial(child)[0] == gu.pass_and_partial(parent)[0] == 0.0
    assert gu.claimed_verdict({"911": _mean(child)}, {"911": _mean(parent)}) == ("keep", ["911"])


def test_flat_pass_count_with_mean_down_fails_the_floor() -> None:
    child = [1.0, 1.0, 0.4, 0.3, 0.3]
    parent = [1.0, 1.0, 0.9, 0.75, 0.85]
    assert gu.format_mean(child) == "mean 0.60 (2/5)" and gu.format_mean(parent) == "mean 0.90 (2/5)"
    verdict, tasks = gu.claimed_verdict({"912": _mean(child), "911": 1.0}, {"912": _mean(parent), "911": 0.0})
    assert (verdict, tasks) == ("down", ["912"])


def test_tolerances() -> None:
    assert gu.claimed_verdict({"a": 0.55, "b": 0.70}, {"a": 0.60, "b": 0.60})[0] == "keep"
    assert gu.claimed_verdict({"a": 0.54, "b": 0.70}, {"a": 0.60, "b": 0.60})[0] == "down"
    assert gu.claimed_verdict({"a": 0.69}, {"a": 0.60})[0] == "no_change"
    assert gu.canary_holds(0.40, 0.60, 0.20) and not gu.canary_holds(0.39, 0.60, 0.20)
    assert gu.claimed_sum_improved({"a": 0.35, "b": 0.35}, {"a": 0.30, "b": 0.30})
    assert not gu.claimed_sum_improved({"a": 0.34, "b": 0.35}, {"a": 0.30, "b": 0.30})


def test_heldout_keep() -> None:
    parent = {"913": 0.2, "914": 0.5, "915": 0.9}
    assert gu.heldout_keep({"913": 0.4, "914": 0.5, "915": 0.9}, parent)[0]
    assert not gu.heldout_keep({"913": 0.3, "914": 0.5, "915": 0.9}, parent)[0]
    keep, detail = gu.heldout_keep({"913": 1.0, "914": 0.5, "915": 0.6}, parent)
    assert not keep and "915" in detail
    assert gu.heldout_keep({"913": 1.0, "914": 0.5, "915": 0.61}, parent)[0]


def _old_mini_gate(child: dict, parent: dict) -> str:
    if any(child[t] + 1e-9 < parent[t] for t in child):
        return "down"
    return "keep" if any(child[t] > parent[t] + 1e-9 for t in child) else "no_change"


@pytest.mark.parametrize("k", [3, 5])
def test_binary_graders_reduce_to_the_old_rules(k) -> None:
    lists = [[1.0 if i < p else 0.0 for i in range(k)] for p in range(k + 1)]
    for c1, c2, p1, p2 in itertools.product(lists, repeat=4):
        child = {"a": _mean(c1), "b": _mean(c2)}
        parent = {"a": _mean(p1), "b": _mean(p2)}
        rate = {t: gu.pass_and_partial(v)[0] for t, v in (("a", c1), ("b", c2))}
        assert rate == child
        assert gu.claimed_verdict(child, parent)[0] == _old_mini_gate(child, parent)
        assert gu.claimed_sum_improved(child, parent) == (sum(map(sum, (c1, c2))) > sum(map(sum, (p1, p2))))
        assert gu.canary_holds(child["a"], parent["a"], 0.20) == (child["a"] >= parent["a"] - 0.20 - 1e-9)


# --- the pipeline wiring -------------------------------------------------------------------

def _pipe(tmp_path, parent_scores, claimed):
    return s.pipe(claimed, parent_job=s.job(tmp_path / "parent_job", parent_scores))


def test_skill_and_code_gates_keep_a_mean_rise_with_no_new_pass(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.delenv("DARWINX_GATE_REASONED_VERDICT", raising=False)
    pipe = _pipe(tmp_path, {"911": [0.3] * 5}, ["911"])
    with caplog.at_level(logging.INFO):
        assert pipe._skill_gate_accepts(s.outcome({"911": [0.7] * 5})) is True
    assert pipe._skill_gate_detail == "keep"
    assert "child mean 0.70 (0/5) parent mean 0.30 (0/5)" in caplog.text
    assert pipe._code_gate_accepts(s.outcome({"911": [0.7] * 5})) is True
    assert pipe._mini_eval_accepts(s.outcome({"911": [0.7] * 5})) is True       # routed to it


def test_skill_gate_rejects_a_mean_drop_at_a_flat_pass_count(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DARWINX_GATE_REASONED_VERDICT", raising=False)
    pipe = _pipe(tmp_path, {"912": [1.0, 1.0, 0.9, 0.75, 0.85], "911": [0.0] * 5}, ["912", "911"])
    out = s.outcome({"912": [1.0, 1.0, 0.4, 0.3, 0.3], "911": [1.0] * 5})
    assert pipe._skill_gate_accepts(out) is False and pipe._skill_gate_detail == "down"
    assert pipe._mini_eval_accepts(out) is False


def test_legacy_gate_does_not_consult_the_mean(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DARWINX_GATE_REASONED_VERDICT", raising=False)
    monkeypatch.delenv("DARWINX_GATE_MIXTURE_GATE", raising=False)
    pipe = _pipe(tmp_path, {"912": [1.0] * 5}, ["912"])
    pipe.cfg.gate_basis = "legacy"
    pipe._skill_gate_accepts = lambda o: pytest.fail("legacy must not reach the mean gate")
    assert pipe._mini_eval_accepts(s.outcome({"912": [0.0] * 5})) is True   # canary passed


def test_parent_mean_comes_from_the_stored_k_samples(tmp_path) -> None:
    pipe = _pipe(tmp_path, {"911": [1.0, 0.5, 0.0]}, ["911"])
    rate, mean, source = pipe._parent_ksample_pass_rate("911")
    assert (round(rate, 3), mean, source.startswith("parentno:")) == (0.333, 0.5, True)
    assert pipe._parent_sample_counts("911") == (1, 3)


def test_gate_report_prints_mean_and_count(tmp_path) -> None:
    pipe = _pipe(tmp_path, {"911": [0.3] * 5, "C1": [1.0] * 5}, ["911"])
    written = {}
    pipe._write_stage = lambda name, body: written.__setitem__(name, body)
    pipe._write_gate_report(1, s.outcome({"911": [1.0, 1.0, 1.0, 0.2, 0.0], "C1": [1.0] * 5}), ["C1"])
    text = written["iter_1_gate.txt"]
    assert "911 role=claimed child mean 0.64 (3/5) parent mean 0.30 (0/5)" in text
    assert "C1 role=canary child mean 1.00 (5/5) parent mean 1.00 (5/5)" in text


def test_final_improved_is_the_claimed_mean_sum(tmp_path, monkeypatch) -> None:
    from tests.unit import test_claimed_passes_true_k_1123 as r18
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "5")
    monkeypatch.setenv("DARWINX_EVAL_FULLSET_TASKS", "X,Y,C1")        # the sum rule (R33)
    parent_job = s.job(tmp_path / "pj", {"X": [0.4] * 5, "Y": [0.3] * 5, "C1": [1.0] * 5})
    parent = SimpleNamespace(task_rewards={"X": 0.0, "Y": 0.0, "C1": 1.0}, subset_label="full@avg5",
                             metadata_json="{}", job_log_path=str(parent_job))
    pipe = r18._pipe(["X", "Y"])

    def final(name, scores):
        return r18._result_k5({"X": 0.0, "Y": 0.0, "C1": 1.0}, s.job(tmp_path / name, scores))

    f1 = final("f1", {"X": [0.6] * 5, "Y": [0.3] * 5, "C1": [0.9] * 5})
    assert pipe._claimed_passes_improved(final=f1, parent_eval=parent, parent_solved=["C1"])
    assert pipe._claimed_task_deltas(final=f1, parent_eval=parent, parent_solved=["C1"])[0] == ["X"]
    f2 = final("f2", {"X": [0.6] * 5, "Y": [0.3] * 5, "C1": [0.7] * 5})     # canary -0.30
    assert not pipe._claimed_passes_improved(final=f2, parent_eval=parent, parent_solved=["C1"])
    f3 = final("f3", {"X": [0.45] * 5, "Y": [0.3] * 5, "C1": [1.0] * 5})    # sum +0.05
    assert not pipe._claimed_passes_improved(final=f3, parent_eval=parent, parent_solved=["C1"])


def test_node_score_is_the_mean_of_task_means(tmp_path) -> None:
    job = s.job(tmp_path / "j", {"X": [1.0, 0.5], "C1": [0.0, 0.0]})
    result = SimpleNamespace(job_dir=job, task_names=["X", "C1", "Z"], task_rewards={"Z": 1.0}, score=0.33)
    hooks = s.FakeHooks()
    score, means = pipeline._mean_node_score(result, hooks.sample_scores)
    assert means == {"X": 0.75, "C1": 0.0, "Z": 1.0} and score == pytest.approx(1.75 / 3)
    assert pipeline._mean_node_score(SimpleNamespace(job_dir=tmp_path / "none", task_names=["X"],
                                                     task_rewards={}, score=0.5),
                                     hooks.sample_scores) == (None, {})


def test_default_hooks_give_no_mean_and_keep_the_eval_score(tmp_path) -> None:
    from beagle.benchmarks.base import EvolveHooks
    job = s.job(tmp_path / "j", {"X": [1.0, 0.5]})       # result.txt is not the generic layout
    result = SimpleNamespace(job_dir=job, task_names=["X"], task_rewards={"X": 1.0}, score=1.0)
    assert pipeline._mean_node_score(result, EvolveHooks().sample_scores) == (None, {})


def test_mini_eval_scores_and_score_come_from_the_samples(tmp_path) -> None:
    job = s.job(tmp_path / "mini", {"911": [0.8, 0.8, 0.8], "C1": [1.0, 1.0, 0.0]})
    pipe = s.pipe(["911"])
    out = pipeline.IterationOutcome(iteration=1, pass_rates_per_task={"911": 0.0, "C1": 2 / 3})
    pipe._attach_task_mean_scores(out, SimpleNamespace(job_dir=job))
    assert out.scores_per_task["911"] == [0.8, 0.8, 0.8]
    assert out.mini_eval_score == pytest.approx((0.8 + 2 / 3) / 2)
    assert out.pass_rates_per_task == {"911": 0.0, "C1": pytest.approx(2 / 3)}


# --- R29 amendment: the "at least one" clause near the ceiling ---------------------------

@pytest.mark.parametrize("parent,child,rose", [
    (0.95, 0.99, True), (0.95, 0.98, False), (0.99, 0.99, False),
    (0.50, 0.59, False), (0.50, 0.60, True), (0.92, 1.00, True), (0.88, 0.98, True),
])
def test_at_least_one_clause_is_capped_at_0_99(parent, child, rose) -> None:
    assert gu.claimed_verdict({"t": child}, {"t": parent})[0] == ("keep" if rose else "no_change")


def test_the_cap_does_not_touch_the_other_rules() -> None:
    assert gu.claimed_verdict({"a": 0.99, "b": 0.85}, {"a": 0.95, "b": 0.92})[0] == "down"
    assert not gu.claimed_sum_improved({"a": 0.99}, {"a": 0.95})
    assert not gu.heldout_keep({"a": 0.99}, {"a": 0.95})[0]
