"""R38 (gate_basis: task_mean, canary_escalate_k): a tripped canary escalates and is judged on pooled
means; node scores are means (kept and no_change children)."""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as s
from tests.unit import test_finalize_ceiling_1123 as r37


def _escalation(tmp_path, monkeypatch, *, child_extra, child_c1=None, **cfg):
    monkeypatch.setenv("DARWINX_GATE_REGRESSION_MARGIN", "0.20")
    out, _p, rec = s.run_iteration(
        tmp_path, monkeypatch, claimed={"075": [0.5] * 5}, canaries={"C1": list(child_c1 or [0.7] * 5)},
        parent={"075": [0.5] * 5, "C1": [1.0] * 5}, extra_child={"C1": list(child_extra)},
        **{"canary_escalate_k": 3, **cfg})
    return out.failed_canary_tasks, len(rec["calls"])


def test_kept_and_no_change_node_scores_are_means(tmp_path, monkeypatch) -> None:
    (tmp_path / "kept").mkdir()
    (tmp_path / "flat").mkdir()
    kept = r37._finalize(tmp_path / "kept", monkeypatch, child_043=[0.99] * 5, parent_043=0.95)
    assert kept["status"] == "done"
    assert kept["score"] == pytest.approx((0.99 + 0.58 + 1.0 + 1.0) / 4)
    flat = r37._finalize(tmp_path / "flat", monkeypatch, child_043=[0.99] * 5, parent_043=0.99)
    reset = [kw for kw in flat["update_node_calls"] if kw.get("status") == "no_change"][-1]
    assert flat["status"] == "no_change" and reset["score"] == 0.885


def test_a_tripped_canary_that_recovers_on_pooled_means_passes(tmp_path, monkeypatch) -> None:
    # child 0.70 x5 < 1.00 - 0.20 trips; +3 x 1.0 -> pooled (3.5 + 3) / 8 = 0.8125 >= parent
    # (5 + 2.7) / 8 - 0.20 = 0.7625.
    failed, drawn = _escalation(tmp_path, monkeypatch, child_extra=[1.0, 1.0, 1.0])
    assert failed == [] and drawn == 2          # node draw + parent draw (parent had < 6)


def test_a_tripped_canary_that_stays_low_fails(tmp_path, monkeypatch) -> None:
    failed, drawn = _escalation(tmp_path, monkeypatch, child_extra=[0.7, 0.7, 0.7])
    assert failed == ["C1"] and drawn == 2


def test_without_canary_escalate_k_nothing_is_drawn(tmp_path, monkeypatch) -> None:
    failed, drawn = _escalation(tmp_path, monkeypatch, child_extra=[1.0] * 3, canary_escalate_k=None)
    assert failed == ["C1"] and drawn == 0


def test_gate_escalate_k_does_not_draw_canary_samples(tmp_path, monkeypatch) -> None:
    """gate_escalate_k keeps only MAIN's meaning (the borderline re-run of the screen)."""
    monkeypatch.setenv("DARWINX_GATE_ESCALATE_K", "10")
    failed, drawn = _escalation(tmp_path, monkeypatch, child_extra=[1.0] * 3, canary_escalate_k=None)
    assert failed == ["C1"] and drawn == 0
