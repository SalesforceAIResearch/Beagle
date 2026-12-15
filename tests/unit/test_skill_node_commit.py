"""Skill nodes commit the staged scope; the sandboxed review cannot (``proposer_sandbox``).

Ported from osworld-v2's test_skill_node_commit_1120, adapted: driven through the golden
harness's ``_run_iteration`` pipeline with ``proposer_sandbox`` on; the code lane's scope (and
its ``deny`` prefix, osworld-v2's hard-coded agent package) comes from a fake ``lane_scope``.
Added: with ``proposer_sandbox`` off the review stage runs as in MAIN.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from beagle.algorithms.darwinx._launch import prepare_import_path
from tests.unit import sandbox_support as ss

prepare_import_path()
from evolve import pipeline


def _run_until_commits(pipe, monkeypatch) -> list[str]:
    seen: dict[str, list[str]] = {}
    real = pipeline.worktree.commits_since

    def spy(monet_dir, base):
        seen["shas"] = real(monet_dir, base)
        raise ss.Stop

    monkeypatch.setattr(pipeline.worktree, "commits_since", spy)
    with pytest.raises(ss.Stop):
        pipe._run_iteration(1)
    return seen["shas"]


def test_skill_node_commits_without_the_review_stage(tmp_path, monkeypatch) -> None:
    monet, _sha = ss.evolvee(tmp_path)
    pipe = ss.iteration_pipe(tmp_path, monet, code_node=False)
    stages: list[str] = []
    pipe._run_proposer = ss.proposer(monet, stages)
    shas = _run_until_commits(pipe, monkeypatch)
    assert shas != []
    assert stages == ["analyze", "implement"]
    assert "memory/wps/SKILL.md" in ss.git(monet, "show", "--name-only", "--format=", "HEAD")


def test_code_node_keeps_the_review_stage_and_unstages_the_deny_prefix(tmp_path, monkeypatch) -> None:
    monet, sha = ss.evolvee(tmp_path, "harness")
    (monet / "harness" / "agentpkg").mkdir()
    (monet / "harness" / "agentpkg" / "own.py").write_text("x\n")
    (monet / "harness" / "glue.py").write_text("y\n")
    pipe = ss.iteration_pipe(tmp_path, monet, code_node=True)
    stages: list[str] = []
    pipe._run_proposer = ss.proposer(monet, stages)
    _run_until_commits(pipe, monkeypatch)
    assert stages == ["analyze", "implement", "review"]
    staged = ss.git(monet, "diff", "--cached", "--name-only").splitlines()
    assert staged == ["harness/glue.py"]
    assert ss.git(monet, "rev-parse", "HEAD") == sha          # the review did not commit


def test_without_proposer_sandbox_review_runs_and_nothing_is_staged(tmp_path, monkeypatch) -> None:
    monet, _sha = ss.evolvee(tmp_path)
    pipe = ss.iteration_pipe(tmp_path, monet, proposer_sandbox=False)
    pipe._run_proposer = lambda *a, **k: pytest.fail("sandboxed stage with proposer_sandbox off")
    calls: list[str] = []

    def run(prompt, **kw):
        calls.append(Path(kw["log_path"]).stem)
        if kw["log_path"].name.endswith("_implement.log"):
            (monet / "memory" / "wps").mkdir(parents=True, exist_ok=True)
            (monet / "memory" / "wps" / "SKILL.md").write_text("# skill\n")
        return type("R", (), {"error": None, "text": "## Plan\n" + "x" * 300, "usage": {}})()

    monkeypatch.setattr(pipeline.meta_agent, "run", run)
    shas = _run_until_commits(pipe, monkeypatch)
    assert calls == ["iter_1_analyze", "iter_1_implement", "iter_1_review"]
    assert shas == []
    assert ss.git(monet, "diff", "--cached", "--name-only") == ""
