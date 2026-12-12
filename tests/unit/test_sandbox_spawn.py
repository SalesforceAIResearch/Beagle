"""The proposer spawn must carry the sandbox wrapper, or the stage rejects (``proposer_sandbox``).

Ported from osworld-v2's test_sandbox_spawn_1120, adapted: "sandbox required" is the caller's
``sandbox=True`` (the pipeline passes it under ``proposer_sandbox``), not ``BEAGLE_BENCHMARK``
or a workspace under the sandbox root; the cursor check is on the vendored ``cursor_agent``
(beagle's ``CursorAgent`` takes no prefix and is refused instead).
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

from beagle.agents.core.base import EditResult
from beagle.algorithms.darwinx import meta_agent as shim
from beagle.algorithms.darwinx._launch import prepare_import_path
from tests.unit import sandbox_support as ss

prepare_import_path()
from evolve import cursor_agent, meta_agent, pipeline, sandbox


class _TakesPrefix:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def edit(self, instruction, workspace, *, plan_mode=False, model=None, timeout_s=None,
             extra_args=None, log_path=None, command_prefix=None, sandbox=False):
        self.kwargs = {"command_prefix": command_prefix, "sandbox": sandbox}
        return EditResult(text="edited", exit_code=0)


class _NoPrefix:
    def edit(self, instruction, workspace, *, plan_mode=False, model=None, timeout_s=None,
             extra_args=None, log_path=None):
        raise AssertionError("spawned without a sandbox wrapper")


def test_shim_forwards_prefix_and_refuses_a_bare_sandboxed_spawn() -> None:
    editor = _TakesPrefix()
    shim.set_editor(editor)
    try:
        kept = shim.run("prompt", "/fx/stage", command_prefix=["sudo", "unshare"], sandbox=True)
        assert kept.exit_code == 0
        assert editor.kwargs == {"command_prefix": ["sudo", "unshare"], "sandbox": True}
        refused = shim.run("prompt", "/fx/stage", sandbox=True)
        assert refused.exit_code == 93
        assert "no sandbox wrapper" in (refused.error or "")
        # Without sandbox=True (proposer_sandbox off) nothing changes: no prefix is passed.
        editor.kwargs = {}
        assert shim.run("prompt", "/fx/stage").exit_code == 0
    finally:
        shim.set_editor(None)


def test_shim_refuses_an_editor_that_cannot_take_the_prefix() -> None:
    shim.set_editor(_NoPrefix())
    try:
        out = shim.run("prompt", "/fx/stage", command_prefix=["sudo"], sandbox=True)
    finally:
        shim.set_editor(None)
    assert out.exit_code == 93 and "takes no command_prefix" in out.error


def test_vendor_dispatch_refuses_without_prefix_and_for_monet_code(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(meta_agent, "_resolve_editor", lambda: None)
    monkeypatch.setattr(cursor_agent, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("spawned")))
    log = tmp_path / "iter_1_analyze.log"
    bare = meta_agent.run("p", workspace=tmp_path, log_path=log, sandbox=True)
    assert (bare.exit_code, bare.error) == (93, "proposer spawn refused: no sandbox wrapper")
    monkeypatch.setenv("META_AGENT", "monet_code")
    out = meta_agent.run("p", workspace=tmp_path, log_path=log, command_prefix=["sudo"], sandbox=True)
    assert out.exit_code == 93 and "monet_code has no sandboxed spawn" in out.error


def test_editor_that_drops_command_prefix_rejects_the_stage(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox, "SANDBOX_ROOT", tmp_path / "sandboxes")
    seen: dict = {}

    def drop(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(exit_code=0, error=None, text="bare", usage={}, tool_calls=[])

    monkeypatch.setattr(pipeline.meta_agent, "run", drop)
    monet, _sha = ss.evolvee(tmp_path, "harness", "env")
    pipe = ss.stage_pipe(tmp_path, monet)
    result, breach = pipe._run_proposer(
        1, "analyze", "look at the skill",
        plan_mode=True, timeout_s=5, log_name="iter_1_analyze.log",
    )
    assert seen["command_prefix"][:4] == ["sudo", "-n", "-E", "unshare"]
    assert seen["sandbox"] is True
    assert result.exit_code == 0
    assert breach == "ineffective"
    pipe._pre_iter_sha = None
    outcome = SimpleNamespace()
    assert pipe._stop_for_sandbox(1, outcome, breach) is True
    assert pipe.decisions == ["reject sandbox_not_effective"]
    assert not (tmp_path / "sandboxes").joinpath("sb1", "iter_1", "analyze", "home").exists()


def test_vendor_cursor_prepends_command_prefix(tmp_path, monkeypatch) -> None:
    rec = tmp_path / "argv.json"
    fake = tmp_path / "cursor-agent"
    fake.write_text("#!" + sys.executable + "\nimport json, os, sys\nsys.stdin.read()\n"
                    f"open({str(rec)!r}, 'w').write(json.dumps("
                    "{'argv': sys.argv, 'sandboxed': os.environ.get('SANDBOXED')}))\n"
                    "print(json.dumps({'type': 'result', 'result': 'ok'}))\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(meta_agent, "_resolve_editor", lambda: None)
    monkeypatch.setenv("META_AGENT", "cursor")
    monkeypatch.setattr(cursor_agent, "_materialize_cursor_home", lambda model, parent: parent)
    out = meta_agent.run("p", workspace=tmp_path / "ws", log_path=tmp_path / "a.log",
                         cursor_bin=str(fake), max_attempts=1,
                         command_prefix=["/usr/bin/env", "SANDBOXED=1"], sandbox=True)
    assert out.exit_code == 0, out.error
    seen = json.loads(rec.read_text())
    assert Path(seen["argv"][0]).name == "cursor-agent"
    assert seen["sandboxed"] == "1"                       # the CLI ran behind the prefix
    assert os.environ.get("SANDBOXED") is None
