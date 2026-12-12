"""Iteration reports under gate_basis: task_mean: ``iter_<i>_layer2.txt`` (the Layer-2 verdict)
and ``iter_<i>_files.txt`` (what the iteration changed). Report only: errors are logged.

Ported from osworld-v2 (``_write_layer2_report`` / ``_write_files_written``; osworld-v2 only
stubbed them in its tests). Legacy: neither file is written."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline

ARGS = {"claimed": {"T1": [1.0] * 3}, "canaries": {"C": [1.0] * 3},
        "parent": {"T1": [0.0] * 3, "C": [1.0] * 3}}
BAD = ("diff --git a/src/agent.py b/src/agent.py\n--- a/src/agent.py\n+++ b/src/agent.py\n"
       "@@ -1 +1,2 @@\n import os\n+if task == 'T1': pass\n")


def _bare(tmp_path):
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = logging.getLogger("reports")
    p.pipeline_log_dir = tmp_path
    return p


def test_layer2_report_is_clean_or_the_violations(tmp_path) -> None:
    from evolve import generalization
    p = _bare(tmp_path)
    p._write_layer2_report(1, [])
    assert (tmp_path / "iter_1_layer2.txt").read_text() == "clean\n"
    found = generalization.scan_diff(BAD, claimed_tasks=["T1"])
    p._write_layer2_report(2, found)
    assert "T1" in (tmp_path / "iter_2_layer2.txt").read_text()


def test_files_written_lists_committed_and_uncommitted_changes(tmp_path, monkeypatch) -> None:
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "t")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "t@t")
    repo, base = tm.skill_repo(tmp_path)
    tm.commit(repo)
    (repo / "scratch.txt").write_text("x")
    p = _bare(tmp_path)
    p.worktree = SimpleNamespace(monet_dir=str(repo))
    p._write_files_written(3, base)
    body = (tmp_path / "iter_3_files.txt").read_text()
    assert "M\tmemory/chrome/SKILL.md" in body and "?? scratch.txt" in body


def test_a_report_error_is_logged_not_raised(tmp_path, caplog) -> None:
    p = _bare(tmp_path / "missing-dir")
    p.worktree = SimpleNamespace(monet_dir=str(tmp_path))
    with caplog.at_level(logging.WARNING):
        p._write_layer2_report(1, [])
        p._write_files_written(1, "HEAD")
    assert "layer2 report failed" in caplog.text and "files written report failed" in caplog.text


@pytest.mark.parametrize("basis,written", [("legacy", False), ("task_mean", True)])
def test_the_iteration_writes_the_reports_only_under_task_mean(tmp_path, monkeypatch, basis, written) -> None:
    _out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis=basis, **ARGS)
    assert ("iter_1_layer2.txt" in rec["written"]) is written
    assert ("iter_1_files.txt" in rec["written"]) is written
    if written:
        assert rec["written"]["iter_1_layer2.txt"] == "clean"


def test_a_layer2_reject_report_names_the_violation(tmp_path, monkeypatch) -> None:
    out, _p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="task_mean", diff=BAD, **ARGS)
    assert out.reverted and "Layer 2" in out.reason
    assert "T1" in rec["written"]["iter_1_layer2.txt"]


def test_an_implement_failure_writes_the_files_report(tmp_path, monkeypatch) -> None:
    """The implement stage fails (meta_agent.run on the implement log): the files report is
    still written, then the iteration returns."""
    from tests.golden import harness
    calls = []
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_write_files_written",
                        lambda self, i, base: calls.append((i, base)))
    orig_set = harness.Patcher.set

    def set_(self, obj, name, value):
        if obj is pipeline.meta_agent and name == "run":
            inner = value

            def value(prompt, **kw):
                if str(kw.get("log_path", "")).endswith("_implement.log"):
                    return SimpleNamespace(error="boom", text="")
                return inner(prompt, **kw)
        return orig_set(self, obj, name, value)
    monkeypatch.setattr(harness.Patcher, "set", set_)
    out, _p, _rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="task_mean", **ARGS)
    assert out.reason == "implement failed: boom"
    assert calls == [(1, "pre")]
