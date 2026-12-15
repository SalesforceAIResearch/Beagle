"""Commit 3 golden guard: with lineage_history, lineage_heldout_tasks/append, near_miss_repair and
lineage_root_commit unset, ``_run_iteration`` and the prompt builders reach none of the lineage
code (no HELDOUT.json read, no SEEN.json write, no state.db scan). With the fields set, each
step runs where osworld-v2 ran it."""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
LINEAGE = ("_stop_for_heldout", "_setup_repair_child", "_compute_lineage_history", "_note_seen_prompt",
           "_write_seen", "_seen_lint", "_lineage_files", "_lineage_heldout", "_lineage_seen",
           "_lineage_root_commit", "_with_lineage_blocks", "_append_lineage_blocks", "_proposer_excluded")
ARGS = {"claimed": {"X": [1.0] * 3}, "canaries": {"C": [1.0] * 3}, "parent": {"X": [0.0] * 3, "C": [1.0] * 3}}


def test_defaults_reach_no_lineage_code(tmp_path, monkeypatch) -> None:
    def boom(name):
        def fail(self, *a, **k):
            raise AssertionError(f"{name} ran under default settings")
        return fail

    for name in LINEAGE:
        monkeypatch.setattr(pipeline.SelfEvolvePipeline, name, boom(name))
    out, p, _rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", **ARGS)
    assert out.reason is None or "heldout" not in str(out.reason)
    assert not any(k in p.__dict__ for k in ("_seen_pending", "_seen_gaps", "_heldout_plan",
                                             "_lineage_history_text", "_repair_text"))


@pytest.mark.parametrize("fields,expected", [
    ({"lineage_history": True},
     ["_compute_lineage_history", "_note_seen_prompt", "_write_seen", "_seen_lint"]),
    ({"lineage_heldout_tasks": ["H"]},
     ["_stop_for_heldout", "_note_seen_prompt", "_write_seen", "_seen_lint"]),
    ({"near_miss_repair": True}, ["_setup_repair_child"]),
    ({"lineage_root_commit": "r" * 40}, []),
])
def test_each_field_turns_on_its_own_steps(tmp_path, monkeypatch, fields, expected) -> None:
    calls: list[str] = []

    def spy(name, result):
        def record(self, *a, **k):
            calls.append(name)
            return result
        return record

    for name, result in (("_stop_for_heldout", False), ("_setup_repair_child", None),
                         ("_compute_lineage_history", None), ("_note_seen_prompt", None),
                         ("_write_seen", None), ("_seen_lint", ([], []))):
        monkeypatch.setattr(pipeline.SelfEvolvePipeline, name, spy(name, result))
    tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", **ARGS, **fields)
    assert calls == expected


def test_lineage_files_are_dropped_from_the_scanned_diff_only_when_on(tmp_path, monkeypatch) -> None:
    seen_diff = ("diff --git a/memory/SEEN.json b/memory/SEEN.json\n--- a/memory/SEEN.json\n"
                 "+++ b/memory/SEEN.json\n@@ -1 +1 @@\n+{\"X\": []}\n")
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_skill_root", lambda self: "memory")
    for name in ("_write_seen", "_note_seen_prompt", "_compute_lineage_history"):
        monkeypatch.setattr(pipeline.SelfEvolvePipeline, name, lambda self, *a, **k: None)
    monkeypatch.setattr(tm, "CODE_DIFF", seen_diff)
    off, _p, _r = tm.run_iteration(tmp_path / "off", monkeypatch, gate_basis="legacy", **ARGS)
    on, _p, _r = tm.run_iteration(tmp_path / "on", monkeypatch, gate_basis="legacy", lineage_history=True, **ARGS)
    assert [getattr(v, "kind", v) for v in off.guard_violations] == ["task_name"]      # MAIN: claimed id hit
    assert on.guard_violations == []
