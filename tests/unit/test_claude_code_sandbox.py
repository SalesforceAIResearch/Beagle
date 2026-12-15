"""Claude Code as the sandboxed proposer (``proposer_sandbox``): the parts of osworld-v2's
test_claude_code_proposer (R12) that commit 2 left for the sandbox commit.

The reads audit of a Claude Code stream (``load_stage_reads`` / ``reads_report``), the spec
binding the Claude install read-only, the refusal of a sandboxed stage without the wrapper on
both entry points, and the ``proposer_sandbox`` dispatch reaching the editor's sandbox shape.
Not ported: the launcher preflight and the campaign-config checks (osworld-v2's
scripts/launch_evolve.sh and examples/evolution configs).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import beagle.agents.claude_code as cc
from beagle.agents.core.edit_driver import CliOutcome
from beagle.algorithms.darwinx._launch import prepare_import_path
from tests.unit import sandbox_support as ss
from tests.unit.test_claude_code_proposer import BASE, KEY, MODEL, SAMPLE, _editor, _env_file

prepare_import_path()
from evolve import meta_agent, pipeline, run_config, sandbox


def test_reads_audit_rows_from_a_claude_stream() -> None:
    rows = sandbox.files_from_log(SAMPLE.read_text())
    assert rows == [
        {"kind": "path", "path": "/sandbox/iter_1/analyze/prompt.md"},
        {"kind": "path", "path": "context/failing"},
        {"kind": "glob", "globPattern": "**/traj.jsonl", "targetDirectory": "context"},
        {"kind": "shell", "command": "ls -la memory/browser", "workingDirectory": ""},
        {"kind": "path", "path": "/data/tasks/task_072.py"},
        {"kind": "shell", "command": "cat /data/results/x/eval.log", "workingDirectory": ""},
        {"kind": "path", "path": "/sandbox/iter_1/analyze/memory"},
        {"kind": "edit", "path": "memory/browser/SKILL.md"},
        {"kind": "edit", "path": "/sandbox/iter_1/analyze/memory/browser/notes.md"},
    ]
    report, denies = sandbox.reads_report("analyze", rows)
    assert [reason for _, reason in denies] == ["task_py", "eval.log"]
    assert report.startswith("# analyze\n")


def test_claude_log_without_tool_events_fails_closed(tmp_path) -> None:
    log = tmp_path / "analyze.log"
    no_tools = [line for line in SAMPLE.read_text().splitlines() if '"tool_use"' not in line]
    log.write_text("\n".join(no_tools) + "\n")
    assert pipeline.load_stage_reads(log, claude_code=True) == ([], "unaudited")
    # The cursor path is unchanged: the same log is not a claude stage there.
    assert pipeline.load_stage_reads(log, claude_code=False) == ([], None)
    log.write_text(SAMPLE.read_text())
    rows, audit = pipeline.load_stage_reads(log, claude_code=True)
    assert audit is None and len(rows) == 9


def test_attempt_logs_are_audited_and_may_lack_tools(tmp_path) -> None:
    log = tmp_path / "analyze.log"
    (tmp_path / "analyze.attempt1.log").write_text(
        '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read",'
        f'"input":{{"file_path":"{ss.HOST}/teacher_index/index.tsv"}}}}]}}}}\n')
    (tmp_path / "analyze.attempt2.log").write_text('{"type":"result","is_error":true,"result":"429"}\n')
    log.write_text(SAMPLE.read_text())
    rows, audit = pipeline.load_stage_reads(log, claude_code=True)
    assert audit is None
    assert rows[0] == {"kind": "path", "path": f"{ss.HOST}/teacher_index/index.tsv"}
    _, denies = sandbox.reads_report("analyze", rows, ss.policy())
    assert (f"{ss.HOST}/teacher_index/index.tsv", "hidden:teacher_index") in denies


@pytest.mark.parametrize("backend, unaudited", [("claude_code", True), ("claude-code", True), ("cursor", False)])
def test_pipeline_passes_the_backend_to_the_audit(tmp_path, monkeypatch, backend, unaudited) -> None:
    """A stage log with no tool events is unaudited only when the proposer is Claude Code."""
    monkeypatch.setattr(sandbox, "SANDBOX_ROOT", tmp_path / "sandboxes")
    monkeypatch.setattr(pipeline.meta_agent, "active_backend", lambda: backend)
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.stage_pipe(tmp_path, monet)

    def run(prompt, *, workspace, log_path, **kw):
        Path(log_path).write_text('{"type":"result","is_error":false,"result":"ok"}\n')
        (Path(workspace) / "namespace_check.txt").write_text("# analyze\n$ ls -A /tmp\n(empty)\n")
        return type("R", (), {"exit_code": 0, "error": None, "text": "ok"})()

    monkeypatch.setattr(pipeline.meta_agent, "run", run)
    _result, breach = pipe._run_proposer(1, "analyze", "p", plan_mode=True, timeout_s=5,
                                         log_name="iter_1_analyze.log")
    assert breach == ("unaudited" if unaudited else None)


def test_sandbox_spec_binds_the_claude_install_read_only(tmp_path) -> None:
    home = tmp_path / "home"
    versions = home / ".local" / "share" / "claude" / "versions"
    versions.mkdir(parents=True)
    (versions / "2.1.330").write_text("binary")
    (home / ".local" / "bin").mkdir(parents=True)
    os.symlink(versions / "2.1.330", home / ".local" / "bin" / "claude")
    root = tmp_path / "stage"
    (root / "home").mkdir(parents=True)
    monet = tmp_path / "monet"
    (monet / "memory").mkdir(parents=True)
    pol = sandbox.Policy.from_config([], [], home=home)
    spec = json.loads(sandbox.write_spec(root, monet, policy=pol, stage="analyze").read_text())
    claude_dir = str(home / ".local" / "share" / "claude")
    assert {"src": claude_dir, "dst": claude_dir, "ro": True} in spec["bind_back"]
    assert spec["symlinks"] == [{
        "path": str(home / ".local" / "bin" / "claude"), "target": str(versions / "2.1.330"),
    }]


def test_shim_refuses_a_sandboxed_stage_without_prefix(tmp_path, monkeypatch) -> None:
    from beagle.algorithms.darwinx import meta_agent as shim
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned without a sandbox"))
    shim.set_editor(cc.ClaudeCodeAgent(_editor(tmp_path).spec))
    try:
        result = shim.run("p", tmp_path / "stage", plan_mode=True, model=MODEL, sandbox=True)
    finally:
        shim.set_editor(None)
    assert result.exit_code == 93


def test_host_editor_gets_the_sandbox_shape_from_the_call(tmp_path, monkeypatch) -> None:
    """An evolver-block editor without ``config.sandbox``: ``sandbox=True`` (proposer_sandbox)
    selects the sandbox shape for that call only."""
    from beagle.agents.core.spec import AgentSpec
    calls = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: calls.append(argv) or CliOutcome(0, SAMPLE.read_text()))
    editor = cc.ClaudeCodeAgent(AgentSpec(name="claude-code", config={
        "env_file": str(_env_file(tmp_path)), "max_attempts": 1}))
    out = editor.edit("p", tmp_path / "ws", plan_mode=True, model=MODEL,
                      command_prefix=["/usr/bin/env"], sandbox=True)
    assert out.ok, out.error
    assert calls[0][0] == "/usr/bin/env" and "stream-json" in calls[0]
    assert editor._sandboxed() is False
    refused = editor.edit("p", tmp_path / "ws", model=MODEL, sandbox=True)
    assert refused.exit_code == 93


def test_meta_agent_claude_code_sandboxed_stage(tmp_path, monkeypatch) -> None:
    """``META_AGENT=claude_code`` + ``sandbox=True``: the editor's sandbox argv behind the prefix,
    the env file's values redacted from the stage log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    rec = tmp_path / "rec.json"
    fake = bindir / "claude"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        f"open({str(rec)!r}, 'w').write(json.dumps({{'argv': sys.argv[1:], 'cwd': os.getcwd(),\n"
        "    'wrapped': os.environ.get('WRAPPED')}))\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-opus-5-5',\n"
        "                  'debug': os.environ['ANTHROPIC_API_KEY']}))\n"
        "print(json.dumps({'type': 'result', 'is_error': False, 'result': 'done'}))\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("META_AGENT", "claude_code")
    config = tmp_path / "campaign.yaml"
    config.write_text(f"claude_code:\n  model: {MODEL}\n  env_file: {_env_file(tmp_path)}\n"
                      "  max_attempts: 1\n")
    monkeypatch.setattr(run_config, "DEFAULT_CONFIG_PATH", config)
    monkeypatch.setattr(meta_agent, "_resolve_editor", lambda: None)
    ws = tmp_path / "stage"
    log = tmp_path / "logs" / "iter_1_analyze.log"
    out = meta_agent.run("analyze", workspace=ws, log_path=log, model=MODEL, plan_mode=True,
                         timeout_s=60, command_prefix=["/usr/bin/env", "WRAPPED=1"], sandbox=True)
    assert out.exit_code == 0, out.error
    seen = json.loads(rec.read_text())
    assert seen["wrapped"] == "1"
    assert seen["argv"][:6] == ["-p", "--model", MODEL, "--output-format", "stream-json", "--verbose"]
    assert os.path.realpath(seen["cwd"]) == os.path.realpath(ws)
    text = log.read_text()
    assert KEY not in text and BASE not in text
