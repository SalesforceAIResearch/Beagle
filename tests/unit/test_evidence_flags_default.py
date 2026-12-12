"""Commit 4 golden guard: with the default hooks and teacher_corpus / failing_claimed_traces /
self_contrast_traces / lineage_history / prompt_dir unset, ``_run_iteration`` and the prompt
builders reach none of the proposer-evidence code; with a field set, only its own step runs.
Also TASKS.json (R44 B, under lineage_history) through ``hooks.tasks_report``."""
from __future__ import annotations

import json

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
EVIDENCE = ("_skill_teacher_block", "_failing_claimed_trace_block", "_self_contrast_trace_block",
            "_write_trace_stats", "_stop_for_trace_stats", "_stop_for_teacher_block", "_write_tasks_report",
            "_inherited_lint_hits", "_record_edit_lint", "_write_lint_report", "_traces_hook",
            "_job_sample_rows", "_format_missing_skills")
ARGS = {"claimed": {"X": [1.0] * 3}, "canaries": {"C": [1.0] * 3}, "parent": {"X": [0.0] * 3, "C": [1.0] * 3}}


def _boom(monkeypatch):
    def boom(name):
        def fail(self, *a, **k):
            raise AssertionError(f"{name} ran under default settings")
        return fail

    for name in EVIDENCE:
        monkeypatch.setattr(pipeline.SelfEvolvePipeline, name, boom(name))


def test_defaults_reach_no_evidence_code(tmp_path, monkeypatch) -> None:
    _boom(monkeypatch)
    out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=tm.FakeHooks(), **ARGS)
    assert out.reason is None or "trace_stats" not in str(out.reason)
    assert not any(n.startswith(("iter_1_lint", "iter_1_trace_stats")) for n in rec["written"])
    for builder in ("analyze", "implement"):
        golden = (tm.harness.GOLDEN_DIR / "prompts" / f"prompt_{builder}_evolve.txt").read_text()
        assert tm.render(builder, tmp_path / builder) == golden


@pytest.mark.parametrize("fields,expected", [
    ({"teacher_corpus": "/fx/index.tsv"}, ["_stop_for_teacher_block", "_write_trace_stats", "_stop_for_trace_stats"]),
    ({"failing_claimed_traces": True}, ["_write_trace_stats", "_stop_for_trace_stats"]),
    ({"self_contrast_traces": True}, ["_write_trace_stats", "_stop_for_trace_stats"]),
    ({"lineage_history": True}, ["_write_trace_stats", "_stop_for_trace_stats", "_write_tasks_report"]),
])
def test_each_field_turns_on_its_own_steps(tmp_path, monkeypatch, fields, expected) -> None:
    calls: list[str] = []

    def spy(name, result):
        def record(self, *a, **k):
            calls.append(name)
            return result
        return record

    for name, result in (("_stop_for_teacher_block", False), ("_write_trace_stats", True),
                         ("_stop_for_trace_stats", False), ("_write_tasks_report", None),
                         ("_compute_lineage_history", None), ("_note_seen_prompt", None),
                         ("_write_seen", None), ("_seen_lint", ([], []))):
        monkeypatch.setattr(pipeline.SelfEvolvePipeline, name, spy(name, result))
    tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", **ARGS, **fields)
    assert [c for c in calls if c not in ("_compute_lineage_history", "_note_seen_prompt", "_write_seen",
                                          "_seen_lint")] == expected


class Report(tm.FakeHooks):
    def __init__(self):
        super().__init__()
        self.ctx = None

    def tasks_report(self, **ctx):
        self.ctx = ctx
        return {"tasks": {t: {"role": "active"} for t in ctx["claimed"]}}


def test_tasks_json_is_the_hooks_report(tmp_path) -> None:
    p = tm.lineage_world(tmp_path, parent_scores={"075": [1.0, 0.0]}, lineage_history=True,
                         guard_canary_tasks=["C1"], subset_tasks=["075", "C1"])
    p._hooks = Report()
    p._write_tasks_report()
    ctx = p.hooks.ctx
    assert ctx["claimed"] == ["075"] and ctx["canaries"] == ["C1"] and ctx["extra_tasks"] == ["075", "C1"]
    assert ctx["root_commit"] == tm.ROOT_SHA and ctx["parent_scores_of"]("075") == [1.0, 0.0]
    body = json.loads((p.cfg.reports_root / "TASKS.json").read_text())
    assert body == {"tasks": {"075": {"role": "active"}}}
    lineage = p._results_root() / f"lineage_{tm.ROOT_SHA[:12]}" / "TASKS.json"
    assert json.loads(lineage.read_text()) == body


def test_no_report_no_file(tmp_path) -> None:
    p = tm.lineage_world(tmp_path, parent_scores={"075": [1.0]}, lineage_history=True)
    p._hooks = tm.FakeHooks()
    p._write_tasks_report()
    assert not (p.cfg.reports_root / "TASKS.json").exists()
