"""gate_basis: task_mean: the mini-eval screen redraws a CLAIMED task whose pass rate is exactly
1/3 or 2/3 at DARWINX_GATE_ESCALATE_K before the verdict (osworld-v2's
``_run_mini_eval_screened``).
Legacy keeps MAIN's borderline (0.34-0.67 score) re-run of every task; that path is also pinned
by the golden ``mini_eval_screened`` cases.

osworld-v2 only stubbed ``_run_mini_eval_screened`` in its tests; these are new."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline

SCREEN = {"A": [1.0, 1.0, 0.0], "B": [1.0, 1.0, 1.0], "C": [1.0, 0.0, 0.0]}   # A 2/3, B 1, C 1/3


def _pipe(tmp_path, monkeypatch, *, esc_k="6", claimed=("A", "B"), redraw=None, **cfg):
    monkeypatch.delenv("DARWINX_EVAL_MINI_EVAL_K", raising=False)
    monkeypatch.setenv("DARWINX_GATE_ESCALATE_K", esc_k)
    p = tm.pipe(list(claimed), mini_eval_k_samples=3, **cfg)
    calls = []

    def mini_eval(tasks, *, iteration, _k_override=None, _job_suffix="", _cwd=None):
        calls.append((list(tasks), _k_override, _job_suffix))
        if _k_override:
            scores = {t: list((redraw or {}).get(t) or [1.0] * _k_override) for t in tasks}
            root = tmp_path / f"job{len(calls)}"
        else:
            scores = {t: SCREEN[t] for t in tasks}
            root = tmp_path / "screen"
        rates = {t: sum(v > 0.99 for v in s) / len(s) for t, s in scores.items()}
        rewards = {t: 1.0 if r >= 0.5 else 0.0 for t, r in rates.items()}
        return SimpleNamespace(job_dir=tm.job(root, scores), score=sum(rates.values()) / len(rates),
                               n_trials=sum(len(s) for s in scores.values()), n_errors=0,
                               task_rewards=rewards, task_pass_rates=rates)
    p._run_mini_eval = mini_eval
    return p, calls


@pytest.mark.parametrize("rate,hit", [(1 / 3, True), (2 / 3, True), (0.0, False), (1.0, False),
                                      (0.5, False), (0.34, False), ("x", False)])
def test_one_or_two_thirds(rate, hit) -> None:
    assert pipeline._pass_rate_is_one_or_two_thirds(rate) is hit


def test_an_ambiguous_claimed_task_is_redrawn_alone_at_the_escalate_k(tmp_path, monkeypatch) -> None:
    p, calls = _pipe(tmp_path, monkeypatch, gate_basis="task_mean", redraw={"A": [1.0] * 5 + [0.0]})
    res = p._run_mini_eval_screened(["A", "B", "C"], iteration=2)
    assert calls == [(["A", "B", "C"], None, ""), (["A"], 6, "_escalate")]   # C is a canary
    assert res.task_pass_rates["A"] == pytest.approx(5 / 6)
    assert res.task_scores["A"] == [1.0] * 5 + [0.0] and res.task_scores["C"] == SCREEN["C"]
    assert res.task_sample_counts == {"A": 6, "B": 3, "C": 3} and res.n_trials == 12
    note = json.loads((tmp_path / "screen" / "escalate.json").read_text())
    assert note["screen_k"] == 3 and note["escalate_k"] == 6
    assert note["redrawn"] == {"A": pytest.approx(5 / 6)}
    # The gate reads the redrawn samples.
    outcome = pipeline.IterationOutcome(iteration=2)
    p._attach_task_mean_scores(outcome, res)
    assert outcome.scores_per_task["A"] == [1.0] * 5 + [0.0]


@pytest.mark.parametrize("esc_k,claimed", [("3", ("A", "B")), ("0", ("A", "B")), ("6", ("B",))])
def test_no_redraw_without_a_higher_k_or_an_ambiguous_claimed_task(tmp_path, monkeypatch, esc_k, claimed) -> None:
    p, calls = _pipe(tmp_path, monkeypatch, esc_k=esc_k, claimed=claimed, gate_basis="task_mean")
    res = p._run_mini_eval_screened(["A", "B", "C"], iteration=1)
    assert len(calls) == 1 and not hasattr(res, "escalate_job_dir")
    assert not (tmp_path / "screen" / "escalate.json").exists()


def test_task_mean_has_no_borderline_rerun(tmp_path, monkeypatch) -> None:
    """Score 2/3 + 1 + 1/3 / 3 = 0.67 is MAIN's borderline band; under task_mean only the
    ambiguous claimed task is redrawn, never the whole panel."""
    p, calls = _pipe(tmp_path, monkeypatch, claimed=("B",), gate_basis="task_mean")
    p._run_mini_eval_screened(["A", "B", "C"], iteration=1)
    assert calls == [(["A", "B", "C"], None, "")]


def test_legacy_keeps_the_borderline_rerun_of_every_task(tmp_path, monkeypatch) -> None:
    p, calls = _pipe(tmp_path, monkeypatch, gate_basis="legacy")
    p._run_mini_eval_screened(["A", "B", "C"], iteration=1)
    assert calls == [(["A", "B", "C"], None, ""), (["A", "B", "C"], 6, "")]
    assert not (tmp_path / "screen" / "escalate.json").exists()
