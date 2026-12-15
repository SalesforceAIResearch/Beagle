"""R37 (gate_basis: task_mean): finalize keeps an R33 keep near the ceiling, and the stored node
score is the mean of per-task means."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit import task_mean_support as s

K = 5


def _finalize(tmp_path, monkeypatch, *, child_043: list[float], parent_043: float):
    scores = {"043": child_043, "069": [0.58] * K, "C1": [1.0] * K, "C2": [1.0] * K}
    parent = {"043": parent_043, "069": 0.58, "C1": 1.0, "C2": 1.0}
    child_rates = {"043": 0.0, "069": 0.0, "C1": 1.0, "C2": 1.0}
    return s.finalize(tmp_path, monkeypatch, child=child_rates, parent=parent, mini={},
                      claimed=["043", "069"], parent_score=0.885, child_scores=scores)


def test_043_from_0_95_to_0_99_is_kept_with_the_child_commit_and_mean_score(tmp_path, monkeypatch) -> None:
    out = _finalize(tmp_path, monkeypatch, child_043=[0.99] * K, parent_043=0.95)
    assert out["status"] == "done"
    assert out["improved"] == ["043"] and out["regressed"] == []
    assert out["score"] == pytest.approx((0.99 + 0.58 + 1.0 + 1.0) / 4)
    kept = [kw for kw in out["update_node_calls"] if kw.get("status") == "completed"]
    assert kept and kept[-1]["commit_sha"] == "c" * 40
    assert kept[-1]["score"] == pytest.approx(out["score"])
    assert out["final"].pass_rate_score == pytest.approx(0.5)        # kept for reporting


def test_0_99_to_0_99_is_no_change(tmp_path, monkeypatch) -> None:
    out = _finalize(tmp_path, monkeypatch, child_043=[0.99] * K, parent_043=0.99)
    assert out["status"] == "no_change" and out["improved"] == []
    reset = [kw for kw in out["update_node_calls"] if kw.get("status") == "no_change"]
    assert reset and reset[-1]["commit_sha"] == "p" * 40
    assert reset[-1]["score"] == 0.885                               # the parent's stored score


def test_deltas_use_claim_rose() -> None:
    src = Path(s.pipeline.__file__).read_text()
    body = src[src.index("    def _claimed_task_deltas"):src.index("    def _final_claimed_means")]
    assert "claim_rose(child, parent)" in body and "CLAIM_MIN_GAIN" not in body


def test_persisted_eval_row_stores_the_mean_and_the_counts(tmp_path) -> None:
    """R37(2)/R18: under task_mean the node_eval row holds the mean, the pass-rate score and the
    per-sample counts; the legacy row keeps the eval's own score."""
    captured = {}
    p = s.pipe(["X"])
    p.cfg.campaign, p.cfg.subset_label = "c", "full"
    s.pipeline.tree.upsert_node_eval, real = (lambda conn, **kw: captured.update(kw)), s.pipeline.tree.upsert_node_eval
    try:
        res = s.result({"X": 0.4, "C1": 1.0}, tmp_path / "j", counts_k=5,
                       scores={"X": [1.0, 1.0, 0.5, 0.0, 0.0], "C1": [1.0] * 5})
        p._persist_node_eval_result(node_id="n", eval_kind="subset_final", result=res)
        assert captured["score"] == pytest.approx((0.5 + 1.0) / 2)
        assert captured["metadata"]["pass_rate_score"] == res.score
        assert captured["metadata"]["task_passes"] == {"X": [2, 5], "C1": [5, 5]}
        p.cfg.gate_basis = "legacy"
        p._persist_node_eval_result(node_id="n", eval_kind="subset_final", result=res)
        assert captured["score"] == res.score and "task_passes" not in captured["metadata"]
    finally:
        s.pipeline.tree.upsert_node_eval = real
