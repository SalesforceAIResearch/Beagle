"""R68 (ported, the commit-4 items): an agent-crash sample may be the failing side of a
self-contrast pair (item 2); every task without a pair has its reason, which reaches the trace
stats (item 3); trace stats fail closed only when the hook produced them and they could not be
written. Items 1 and 4 (merged gate rows, ``_mark_failed``) belong to the lineage and gate commits.
Rewritten against fake hooks."""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as tm
from tests.unit.test_self_contrast_child_pass_1124 import _pipe

ARGS = {"claimed": {"X": [1.0] * 3}, "canaries": {"C": [1.0] * 3}, "parent": {"X": [0.0] * 3, "C": [1.0] * 3}}


def test_a_crash_only_failing_side_still_pairs_and_no_pair_reasons_are_recorded(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0, 1.0, 1.0, 1.0, 1.0]}, child_scores={"075": [1.0]})
    crashed = tmp_path / "jobs" / "parent" / "native" / "tasks" / "075__s0"
    (crashed / "crash.json").write_text("{}")
    block = p._self_contrast_trace_block()
    assert "#### contrast task 075 FAILED sample 075__s0" in block
    assert p._self_contrast_no_pair == {}
    (crashed / "crash.json").unlink()
    (crashed / "infra.json").write_text("{}")
    assert p._self_contrast_trace_block() == ""
    assert p._self_contrast_no_pair == {
        "075": "parent passed every valid sample (4/4); its failing sample(s) are void: 075__s0 (infra.json)"}


def test_the_no_pair_reason_reaches_the_trace_stats(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [1.0] * 3}, child_scores=None)
    p._self_contrast_trace_block()
    written = {}
    p.prompts_dir_path = tmp_path
    p._write_stage = lambda name, body: written.__setitem__(name, body)
    assert p._write_trace_stats(1, "prompt", None) and not p._stop_for_trace_stats(1, None)
    assert ("self_contrast task=075 no_pair reason=parent passed every valid sample (3/3)"
            in written["iter_1_trace_stats.txt"])


def test_lineage_history_adds_its_line(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [1.0] * 3}, child_scores=None, lineage_history=True)
    p._hooks = tm.FakeHooks()                                 # no trace stats from the benchmark
    p._lineage_history_text, p._lineage_history_nodes = "x" * 12, 2
    written = {}
    p.prompts_dir_path = tmp_path
    p._write_stage = lambda name, body: written.__setitem__(name, body)
    assert p._write_trace_stats(1, "prompt", None)
    assert written == {"iter_1_trace_stats.txt": "lineage_history chars=12 nodes=2\n"}


def test_nothing_to_write_is_not_a_failure(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [1.0] * 3}, child_scores=None)
    p._hooks = tm.FakeHooks()
    p.prompts_dir_path = tmp_path
    p._write_stage = lambda name, body: pytest.fail("nothing should be written")
    assert p._write_trace_stats(1, "prompt", None) is False
    assert not p._stop_for_trace_stats(1, None)


class _Raising(tm.TraceHooks):
    def proposer_traces(self, block, **ctx):
        if block == "trace_stats":
            raise RuntimeError("stats down")
        return super().proposer_traces(block, **ctx)


def test_a_trace_stats_failure_rejects_the_iteration(tmp_path, monkeypatch) -> None:
    out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=_Raising(),
                                    self_contrast_traces=True, **ARGS)
    assert out.reason == "trace_stats_failed"
    assert rec["written"]["iter_1_trace_stats.txt"] == "trace stats failed: RuntimeError\n"
    assert rec["written"]["iter_1_decision.txt"] == "reject trace_stats_failed"


def test_trace_stats_are_written_after_analyze_when_a_block_is_on(tmp_path, monkeypatch) -> None:
    out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=tm.TraceHooks(),
                                    self_contrast_traces=True, **ARGS)
    assert out.reason != "trace_stats_failed"
    assert rec["written"]["iter_1_trace_stats.txt"] == "teacher_tasks=none\n"


def test_defaults_write_no_trace_stats(tmp_path, monkeypatch) -> None:
    hooks = tm.TraceHooks()
    _out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=hooks, **ARGS)
    assert "iter_1_trace_stats.txt" not in rec["written"] and hooks.calls == []
