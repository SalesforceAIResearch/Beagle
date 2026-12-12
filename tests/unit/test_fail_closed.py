"""A reads log, an instruction source or a sandbox that fails must reject the stage.

Ported from osworld-v2's test_fail_closed_1120, adapted. Kept: the unreadable reads log
(``load_stage_reads`` -> ``sandbox_unaudited``). Its other two cases are PR2's and already in
the suite through the hooks (the lint crash: ``_hook_edit_lint`` -> ``edit_lint_crashed``; the
teacher block: ``_stop_for_teacher_block``). Added: the commit-3 fail-closed paths (a missing
instruction from ``hooks.claimed_instructions``, a hook that raises, no skill directory to
bind, every ``_stop_for_sandbox`` reason).
"""
from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx._launch import prepare_import_path
from beagle.benchmarks.base import EvolveHooks
from tests.unit import sandbox_support as ss

prepare_import_path()
from evolve import pipeline as pl
from evolve import sandbox


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_unreadable_log_is_sandbox_unaudited(tmp_path: Path) -> None:
    log = tmp_path / "iter_1_analyze.log"
    log.write_text("{}\n", encoding="utf-8")
    os.chmod(log, 0)
    try:
        opened, audit = pl.load_stage_reads(log)
    finally:
        os.chmod(log, stat.S_IRUSR | stat.S_IWUSR)
    assert opened == [] and audit == "unaudited"
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet)
    outcome = SimpleNamespace()
    assert pipe._stop_for_sandbox(1, outcome, "unaudited") is True
    assert pipe.decisions == ["reject sandbox_unaudited"]


@pytest.mark.parametrize("breach, decision, reason", [
    ("unavailable", "reject sandbox_unavailable", "sandbox unavailable"),
    ("missing_instruction", "reject missing_instruction", "missing_instruction"),
])
def test_every_breach_stops(tmp_path, breach, decision, reason) -> None:
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet)
    outcome = SimpleNamespace()
    assert pipe._stop_for_sandbox(1, outcome, breach) is True
    assert (pipe.decisions, outcome.reason) == ([decision], reason)
    assert pipe._stop_for_sandbox(1, SimpleNamespace(), None) is False


def test_missing_instruction_stops_before_analyze(tmp_path) -> None:
    monet, _ = ss.evolvee(tmp_path)
    hooks = ss.SandboxHooks(instructions={"018": "Schedule the review."})
    pipe = ss.stage_pipe(tmp_path, monet, hooks=hooks, claimed=["018", "043"],
                         guard_canary_tasks=["077"])
    outcome = SimpleNamespace()
    assert pipe._stop_for_missing_instruction(1, outcome) is True
    assert hooks.asked == [["018", "043", "077"]]
    assert pipe.decisions == ["reject missing_instruction"]
    assert pipe._instructions == {"018": "Schedule the review.", "043": "", "077": ""}


def test_raising_instruction_hook_is_a_missing_instruction(tmp_path) -> None:
    class Boom(ss.SandboxHooks):
        def claimed_instructions(self, task_ids):
            raise RuntimeError("task files down")
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet, hooks=Boom(), claimed=["018"])
    assert pipe._stop_for_missing_instruction(1, SimpleNamespace()) is True


def test_default_hooks_have_no_instruction_check(tmp_path) -> None:
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet, hooks=EvolveHooks(), claimed=["018"])
    assert pipe._stop_for_missing_instruction(1, SimpleNamespace()) is False
    assert pipe.decisions == []


def test_stage_without_an_instruction_is_refused_before_the_spawn(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox, "SANDBOX_ROOT", tmp_path / "sandboxes")
    monkeypatch.setattr(pl.meta_agent, "run", lambda *a, **k: pytest.fail("spawned"))
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet, hooks=ss.SandboxHooks(), claimed=["018"])
    pipe._failing_samples = lambda task: []
    assert pipe._run_proposer(1, "analyze", "p", plan_mode=True, timeout_s=5,
                              log_name="iter_1_analyze.log") == (None, "missing_instruction")


def test_no_skill_directory_is_sandbox_unavailable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox, "SANDBOX_ROOT", tmp_path / "sandboxes")
    monkeypatch.setattr(pl.meta_agent, "run", lambda *a, **k: pytest.fail("spawned"))
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet)
    pipe._skill_root = lambda: ""
    assert pipe._run_proposer(1, "analyze", "p", plan_mode=True, timeout_s=5,
                              log_name="iter_1_analyze.log") == (None, "unavailable")


@pytest.mark.parametrize("exit_code, breach", [(91, "unavailable"), (93, "ineffective")])
def test_wrapper_exit_codes_reject(tmp_path, monkeypatch, exit_code, breach) -> None:
    monkeypatch.setattr(sandbox, "SANDBOX_ROOT", tmp_path / "sandboxes")
    monkeypatch.setattr(pl.meta_agent, "run", lambda *a, **k: SimpleNamespace(exit_code=exit_code, error="x"))
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet)
    _result, got = pipe._run_proposer(1, "analyze", "p", plan_mode=True, timeout_s=5,
                                      log_name="iter_1_analyze.log")
    assert got == breach
