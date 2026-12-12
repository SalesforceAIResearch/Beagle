"""R9 (ported): the final eval keeps its measured value; under gate_basis: task_mean improved/regressed
come from the claimed tasks' means plus canary drops (R9(b)), and the keep is the claimed rule."""
from __future__ import annotations

import logging

import pytest

from tests.unit import task_mean_support as s


def test_measured_claimed_task_keeps_its_final_value(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"X": 0.2, "Y": 1.0, "C1": 1.0, "C2": 0.0},
                     parent={"X": 0.2, "Y": 0.0, "C1": 1.0, "C2": 0.0}, mini={"X": 1.0, "Y": 1.0})
    assert out["final"].task_rewards["X"] == pytest.approx(0.2)
    assert "X" not in out["final"].solved_tasks and "X" not in out["solved"]
    assert out["improved"] == ["Y"]


def test_r9a_is_inert_under_legacy_and_active_under_task_mean(tmp_path, monkeypatch) -> None:
    """R9(a) runs only under task_mean; legacy keeps MAIN's copy of every mini-eval win."""
    kw = {"child": {"X": 0.2, "Y": 1.0, "C1": 1.0, "C2": 0.0},
          "parent": {"X": 0.2, "Y": 0.0, "C1": 1.0, "C2": 0.0}, "mini": {"X": 1.0, "Y": 1.0}}
    legacy = s.finalize(tmp_path / "legacy", monkeypatch, gate_basis="legacy",
                        final_keep_rule="score", **kw)
    assert legacy["final"].task_rewards["X"] == 1.0 and "X" in legacy["solved"]
    assert "X" in legacy["improved"]
    mean = s.finalize(tmp_path / "mean", monkeypatch, **kw)
    assert mean["final"].task_rewards["X"] == pytest.approx(0.2) and "X" not in mean["solved"]


def test_canary_rise_is_not_improved(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"X": 0.0, "Y": 1.0, "C1": 1.0, "C2": 1.0},
                     parent={"X": 0.0, "Y": 0.0, "C1": 0.4, "C2": 1.0}, mini={"Y": 1.0})
    assert out["improved"] == ["Y"] and out["regressed"] == []


def test_claimed_drop_below_one_is_regressed(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"X": 0.0, "Y": 0.0, "C1": 1.0, "C2": 0.0},
                     parent={"X": 0.0, "Y": 0.2, "C1": 1.0, "C2": 0.0}, mini={})
    assert out["regressed"] == ["Y"] and out["improved"] == []


def test_claimed_task_missing_from_panel_still_propagates(tmp_path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO):
        out = s.finalize(tmp_path, monkeypatch, child={"Y": 0.0, "C1": 1.0, "C2": 0.0},
                         parent={"Y": 0.0, "C1": 1.0, "C2": 0.0}, mini={"X": 1.0, "Y": 1.0})
    assert out["final"].task_rewards["X"] == 1.0 and "X" in out["solved"]
    assert out["improved"] == ["X"]
    assert "surfaced ['X'] skipped (measured in final) ['Y']" in caplog.text


def test_canary_drop_stays_in_regressed(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"X": 0.0, "Y": 1.0, "C1": 0.4, "C2": 0.0},
                     parent={"X": 0.0, "Y": 0.0, "C1": 1.0, "C2": 0.0}, mini={"Y": 1.0})
    assert out["improved"] == ["Y"] and out["regressed"] == ["C1"]
    assert out["persisted"]["deltas"] == (["Y"], ["C1"])


def test_net_zero_claimed_with_a_canary_rise_is_no_change(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"084": 0.2, "029": 0.0, "073": 1.0, "C2": 1.0},
                     parent={"084": 0.0, "029": 0.2, "073": 0.4, "C2": 1.0}, mini={"084": 1.0},
                     claimed=["084", "029"], parent_score=(0.0 + 0.2 + 0.4 + 1.0) / 4)
    assert out["score"] > (0.0 + 0.2 + 0.4 + 1.0) / 4
    assert "073" not in out["improved"] and out["status"] == "no_change"


def test_one_more_claimed_pass_with_flat_canaries_is_done(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"084": 0.2, "029": 0.2, "073": 0.4, "C2": 1.0},
                     parent={"084": 0.0, "029": 0.2, "073": 0.4, "C2": 1.0}, mini={},
                     claimed=["084", "029"], parent_score=(0.0 + 0.2 + 0.4 + 1.0) / 4)
    assert out["improved"] == ["084"] and out["status"] == "done"


def test_claimed_gain_with_a_canary_below_the_floor_is_no_change(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"084": 0.4, "029": 0.2, "073": 0.4, "C2": 1.0},
                     parent={"084": 0.0, "029": 0.2, "073": 1.0, "C2": 1.0}, mini={},
                     claimed=["084", "029"], parent_score=0.0)
    assert out["status"] == "no_change"


def test_claimed_gain_wins_even_when_the_score_falls(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"084": 0.2, "029": 0.2, "073": 0.8, "C2": 0.0},
                     parent={"084": 0.0, "029": 0.2, "073": 1.0, "C2": 0.0}, mini={},
                     claimed=["084", "029"], parent_score=0.9)
    assert out["score"] < 0.9 and out["status"] == "done"
