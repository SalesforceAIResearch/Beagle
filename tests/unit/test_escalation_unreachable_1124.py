"""R51-2: skip canary escalation only when even the best case cannot hold: every extra child sample
1.0, and (parents with < 6 samples are resampled) every parent resample 0."""
from __future__ import annotations

import logging

from beagle.algorithms.darwinx.vendor.evolve.gate_units import escalation_unreachable
from tests.unit import task_mean_support as s
from tests.unit import test_r38_scores_escalation_stall_1123 as r38


def test_the_chrome3a_028_example_is_not_skippable() -> None:
    child = [0.5, 0.5, 0.4, 0.5, 0.0]
    assert escalation_unreachable(child, [1.0] * 5, 0.20, 3, parent_redrawn=True) is None
    assert escalation_unreachable(child, [1.0] * 6, 0.20, 3, parent_redrawn=False)


def test_a_truly_unreachable_case_is_skipped(tmp_path, monkeypatch, caplog) -> None:
    note = escalation_unreachable([0.0] * 5, [1.0] * 5, 0.20, 3, parent_redrawn=True)
    assert note.startswith("escalation skipped: unreachable (child 0.00/5 -> max 0.3750 < lowest floor 0.4250")
    with caplog.at_level(logging.INFO):
        failed, drawn = r38._escalation(tmp_path, monkeypatch, child_extra=[1.0] * 3, child_c1=[0.0] * 5)
    assert failed == ["C1"] and drawn == 0
    assert "canary C1 escalation skipped: unreachable" in caplog.text


def test_a_reachable_case_still_escalates(tmp_path, monkeypatch) -> None:
    failed, drawn = r38._escalation(tmp_path / "a", monkeypatch, child_extra=[1.0] * 3)
    assert failed == [] and drawn == 2
    failed, drawn = r38._escalation(tmp_path / "b", monkeypatch, child_extra=[0.4] * 3, child_c1=[0.4] * 5)
    assert failed == ["C1"] and drawn == 2


def test_the_note_is_in_the_gate_record(tmp_path) -> None:
    pipe = s.pipe(["072"], parent_job=s.job(tmp_path / "pj", {"072": [0.4] * 5, "C1": [1.0] * 5}))
    written = {}
    pipe._write_stage = lambda name, body: written.__setitem__(name, body)
    out = s.outcome({"072": [0.4] * 5, "C1": [0.0] * 5})
    out.escalation_notes = {"C1": "escalation skipped: unreachable (child 0.00/5 -> max 0.3750 < ...)"}
    pipe._write_gate_report(1, out, ["C1"])
    assert "C1 escalation skipped: unreachable (child 0.00/5" in written["iter_1_gate.txt"]
