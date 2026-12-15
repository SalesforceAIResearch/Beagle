"""R33 (final_keep_rule: claimed): without a per-node full-set eval, the final keep is the
claimed_verdict rule; with one, the claimed sum +0.10 rule."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as s
from tests.unit import test_claimed_passes_true_k_1123 as r18

CLAIMED = ["043", "069", "072"]
PARENT = {"043": [0.95] * 5, "069": [0.58] * 5, "072": [0.90] * 5, "028": [1.0] * 5, "030": [1.0] * 5}


def _improved(tmp_path: Path, child: dict, caplog) -> tuple[bool, list[str]]:
    scores = {**PARENT, **child}
    name = "final_" + "_".join(f"{t}{v[0]}" for t, v in sorted(child.items()))
    final_job = s.job(tmp_path / name, scores)
    parent_job = tmp_path / "parent_job"
    if not parent_job.exists():
        s.job(parent_job, PARENT)
    rates = {t: 0.0 for t in scores}
    final = r18._result_k5(rates, final_job)
    parent = SimpleNamespace(task_rewards=dict(rates), subset_label="full@avg5",
                             metadata_json="{}", job_log_path=str(parent_job))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        out = r18._pipe(CLAIMED)._claimed_passes_improved(final=final, parent_eval=parent, parent_solved=[])
    return out, [r.getMessage() for r in caplog.records if r.getMessage().startswith("keep rule:")]


@pytest.fixture
def no_fullset(monkeypatch):
    monkeypatch.delenv("DARWINX_EVAL_FULLSET_TASKS", raising=False)
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "5")


def test_043_up_to_0_99_with_the_rest_flat_keeps(tmp_path, no_fullset, caplog) -> None:
    out, rule = _improved(tmp_path, {"043": [0.99] * 5}, caplog)
    assert out is True and rule == ["keep rule: claimed_verdict (no fullset)"]


def test_another_claimed_task_down_0_06_does_not_keep(tmp_path, no_fullset, caplog) -> None:
    assert _improved(tmp_path, {"043": [0.99] * 5, "072": [0.84] * 5}, caplog)[0] is False


def test_a_canary_down_to_0_70_does_not_keep(tmp_path, no_fullset, caplog) -> None:
    assert _improved(tmp_path, {"043": [0.99] * 5, "028": [0.70] * 5}, caplog)[0] is False


def test_with_a_fullset_eval_the_sum_rule_stays(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("DARWINX_EVAL_FULLSET_TASKS", "043,069,072,028,030,001")
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "5")
    out, rule = _improved(tmp_path, {"043": [0.99] * 5}, caplog)
    assert out is False and rule == ["keep rule: claimed sum +0.10"]
    assert _improved(tmp_path, {"043": [0.99] * 5, "069": [0.68] * 5}, caplog)[0] is True


def test_score_keep_rule_ignores_the_claimed_rule(tmp_path, monkeypatch) -> None:
    """final_keep_rule: score (the default) keeps MAIN's score > parent, even under task_mean."""
    out = s.finalize(tmp_path, monkeypatch, child={"X": 1.0, "Y": 0.0, "C1": 0.0},
                     parent={"X": 0.0, "Y": 0.0, "C1": 1.0}, mini={}, parent_score=0.2,
                     final_keep_rule="score")
    assert out["status"] == "done"                          # 0.33 > 0.2 despite the canary drop
