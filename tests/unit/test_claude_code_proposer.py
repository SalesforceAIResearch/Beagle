"""Claude Code as the proposer backend (``beagle.agents.claude_code``).

Ported from osworld-v2's test_claude_code_proposer (R12), adapted: the sandbox shape is selected
by ``config.sandbox`` (commit 3 wires it from ``proposer_sandbox``); the reads-audit, launcher
preflight, sandbox-spec and campaign-config parts belong to the sandbox commit and are not here.
Added: the host shape (the default) against the retired ``vendor/evolve/claude_code_agent.py``
argv/env/cwd, both entry points (``META_AGENT=claude_code`` and the ``claude_code:`` YAML block),
the /health preflight (auto, on, off), and the four-bucket usage. No network, no real ``claude``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import beagle as bgl
import beagle.agents.claude_code as cc
from beagle.agents.core.edit_driver import CliOutcome
from beagle.agents.core.spec import AgentSpec

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "tests" / "fixtures" / "claude_code_stream_sample.jsonl"
MODEL = "claude-opus-5-5"
BASE = "http://127.0.0.1:59999/relay-secret-path"
KEY = "fake-proposer-key-r12"
PREFIX = ["sudo", "-n", "-E", "unshare", "--mount", "--", "python", "enter.py", "spec.json", "--"]
JSON_RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False,
                          "result": "the answer", "duration_ms": 7,
                          "usage": {"input_tokens": 11, "cache_creation_input_tokens": 3,
                                    "cache_read_input_tokens": 50, "output_tokens": 9}})


def _env_file(tmp_path: Path, *, base: str = BASE, key: str = KEY, mode: int = 0o600) -> Path:
    path = tmp_path / "infra-env"
    path.write_text(f"export ANTHROPIC_BASE_URL={base}\nANTHROPIC_API_KEY='{key}'\n")
    path.chmod(mode)
    return path


def _editor(tmp_path: Path, **config) -> cc.ClaudeCodeAgent:
    """A sandbox-shape editor (the shape the osworld-v2 tests exercised)."""
    spec = bgl.agents.build("claude-code").spec
    spec.config = {"sandbox": True, "env_file": str(_env_file(tmp_path)), "max_attempts": 1, **config}
    return cc.ClaudeCodeAgent(spec)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """No test reaches a real relay: the inherited base URL is cleared and /health refuses
    unless a test installs its own ``urlopen``."""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr(cc.urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("network disabled in tests")))


def _host(**config) -> cc.ClaudeCodeAgent:
    return cc.ClaudeCodeAgent(AgentSpec(name="claude-code", config=dict(config)))


# --- sandbox shape: argv --------------------------------------------------------------


@pytest.mark.parametrize("plan_mode,mode", [(True, "plan"), (False, "acceptEdits")])
def test_editor_argv(tmp_path, monkeypatch, plan_mode, mode) -> None:
    calls = []

    def fake_run_cli(argv, **kw):
        calls.append((argv, kw))
        return CliOutcome(exit_code=0, stdout=SAMPLE.read_text())

    monkeypatch.setattr(cc, "run_cli", fake_run_cli)
    editor = _editor(tmp_path, bin="/opt/claude", thinking="on")
    result = editor.edit("the prompt", tmp_path / "ws", plan_mode=plan_mode, model=MODEL,
                         command_prefix=PREFIX, log_path=tmp_path / "stage.log")
    assert result.ok, result.error
    (argv, kw), = calls
    assert argv[: len(PREFIX)] == PREFIX
    assert argv[len(PREFIX):] == [
        "/opt/claude", "-p", "--model", MODEL,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", mode,
        "--bare", "--strict-mcp-config", "--no-session-persistence",
        "--settings", json.dumps({"alwaysThinkingEnabled": True}),
    ]
    assert kw["prompt"] == "the prompt"        # stdin, not argv
    assert kw["cwd"] == tmp_path / "ws"
    env = kw["env"]
    assert env["ANTHROPIC_BASE_URL"] == BASE and env["ANTHROPIC_API_KEY"] == KEY
    assert env["DISABLE_TELEMETRY"] == "1"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert sorted(kw["redact"]) == sorted([BASE, KEY])
    assert all(KEY not in a and BASE not in a for a in argv)
    assert result.text.startswith("## Plan")    # the ExitPlanMode body
    # Usage normalised into the four disjoint buckets (Anthropic: cache in addition to input).
    assert result.usage == {"prompt": 550, "completion": 80, "total": 630,
                            "input_uncached": 120, "cache_read": 400, "cache_write": 30}


def test_thinking_off_and_default(tmp_path, monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: seen.append(argv) or CliOutcome(0, SAMPLE.read_text()))
    _editor(tmp_path, thinking="off").edit("p", tmp_path, model=MODEL, command_prefix=PREFIX)
    _editor(tmp_path).edit("p", tmp_path, model=MODEL, command_prefix=PREFIX)
    assert json.dumps({"alwaysThinkingEnabled": False}) in seen[0]
    assert "--settings" not in seen[1]


def test_registered_as_the_claude_code_evolver() -> None:
    from beagle.cli._canonical import _adapter_for
    assert _adapter_for("claude-code") == "claude-code"
    editor = bgl.agents.build("claude-code")
    assert editor.can_be_evolver()
    assert editor.name == "claude-code"


def test_evolver_block_builds_the_editor_with_its_knobs() -> None:
    from beagle.cli._canonical import agent_dict
    from beagle.config import AgentConfig
    evolver = {"harness": {"name": "claude-code"}, "model": {"name": MODEL},
               "extra_args": {"claude_code_args": {"thinking": "on", "base_url": "http://127.0.0.1:28092"}}}
    editor = bgl.agents.build(AgentConfig.model_validate(agent_dict(evolver)).to_spec())
    assert isinstance(editor, cc.ClaudeCodeAgent)
    assert editor.spec.model.name == MODEL
    assert editor.config["thinking"] == "on"
    assert cc.proposer_base_url(editor.config) == "http://127.0.0.1:28092"


# --- sandbox shape: refusal -----------------------------------------------------------


@pytest.mark.parametrize("prefix", [None, []])
def test_refused_without_command_prefix(tmp_path, monkeypatch, prefix) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned without a sandbox"))
    result = _editor(tmp_path).edit("p", tmp_path, model=MODEL, command_prefix=prefix)
    assert result.exit_code == 93
    assert result.error == "claude-code spawn refused: no sandbox wrapper"


def test_sandbox_needs_an_env_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned without an env file"))
    editor = _editor(tmp_path)
    del editor.spec.config["env_file"]
    result = editor.edit("p", tmp_path, model=MODEL, command_prefix=PREFIX)
    assert result.exit_code == 2 and "env_file" in result.error


def test_host_shape_refuses_a_command_prefix(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned"))
    result = _host(bin="/opt/claude").edit("p", tmp_path, command_prefix=PREFIX)
    assert result.exit_code == 2 and "config.sandbox" in result.error


def test_env_file_readable_by_others_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned with a loose env file"))
    editor = _editor(tmp_path)
    editor.spec.config["env_file"] = str(_env_file(tmp_path, mode=0o644))
    result = editor.edit("p", tmp_path, model=MODEL, command_prefix=PREFIX)
    assert result.exit_code == 2 and "mode 600" in (result.error or "")
    assert KEY not in (result.error or "") and BASE not in (result.error or "")


# --- served model ---------------------------------------------------------------------


def test_editor_fails_a_stage_served_by_another_model(tmp_path, monkeypatch) -> None:
    downgraded = SAMPLE.read_text().replace('"model":"claude-opus-5-5"', '"model":"claude-haiku-5-5"')
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, downgraded))
    result = _editor(tmp_path).edit("p", tmp_path, model=MODEL, command_prefix=PREFIX)
    assert not result.ok
    assert result.error == "claude-code served model claude-haiku-5-5 is not the requested claude-opus-5-5"


def test_sandbox_retries_keep_attempt_logs(tmp_path, monkeypatch) -> None:
    log = tmp_path / "logs" / "iter_1_analyze.log"
    outs = iter([CliOutcome(1, "rate limit exceeded", error="exit 1"), CliOutcome(0, SAMPLE.read_text())])

    def fake_run_cli(argv, *, log_path, **kw):
        outcome = next(outs)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(outcome.stdout)
        return outcome

    monkeypatch.setattr(cc, "run_cli", fake_run_cli)
    monkeypatch.setattr(cc.time, "sleep", lambda s: None)
    result = _editor(tmp_path, max_attempts=3).edit("p", tmp_path, model=MODEL,
                                                    command_prefix=PREFIX, log_path=log)
    assert result.ok
    assert (log.parent / "iter_1_analyze.attempt1.log").read_text() == "rate limit exceeded"


# --- redaction ------------------------------------------------------------------------


def test_stage_log_and_stream_never_hold_the_url_or_key(tmp_path) -> None:
    """A fake claude that echoes its env into the stream: the log must not keep either value."""
    fake = tmp_path / "claude"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        "sys.stdin.read()\n"
        "leak = os.environ['ANTHROPIC_BASE_URL'] + ' ' + os.environ['ANTHROPIC_API_KEY']\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-opus-5-5',\n"
        "                  'claude_code_version': '2.1.330', 'debug': leak}))\n"
        "print(json.dumps({'type': 'assistant', 'message': {'model': 'claude-opus-5-5', 'content': [\n"
        "    {'type': 'tool_use', 'name': 'Bash', 'input': {'command': 'curl ' + leak}},\n"
        "    {'type': 'text', 'text': 'base ' + os.environ['ANTHROPIC_BASE_URL'] + '/'}]}}))\n"
        "print(json.dumps({'type': 'result', 'is_error': False, 'result': leak}))\n"
        "print('stderr-ish ' + leak, file=sys.stderr)\n"
    )
    fake.chmod(0o700)
    log = tmp_path / "cursor_logs" / "iter_1_analyze.log"
    editor = _editor(tmp_path, bin=str(fake))
    result = editor.edit("p", tmp_path / "ws", plan_mode=True, model=MODEL,
                         command_prefix=["/usr/bin/env"], log_path=log)
    assert result.ok, result.error
    text = log.read_text()
    for blob in (text, result.text, json.dumps(result.tool_calls)):
        assert KEY not in blob and BASE not in blob
    assert text.count("[redacted]") >= 6
    assert {"name": "Bash", "input": {"command": "curl [redacted] [redacted]"}} in result.tool_calls


# --- host shape (the default): parity with the retired backend ------------------------


def _main_argv(claude: str, prompt: str, model: str, plan_mode: bool, effort: str | None,
               extra_args: list[str] | None) -> list[str]:
    """The retired vendor/evolve/claude_code_agent.run argv (73e112f), verbatim."""
    cmd = [claude, "-p", prompt, "--output-format", "json", "--model", model]
    cmd += ["--permission-mode", "plan"] if plan_mode else ["--dangerously-skip-permissions"]
    if effort:
        cmd += ["--effort", effort]
    return cmd + list(extra_args or [])


def _main_env(parent: dict[str, str]) -> dict[str, str]:
    """The retired ``_child_env`` (73e112f), verbatim."""
    env = dict(parent)
    for key in list(env):
        if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE") or key == "CLAUDE_EFFORT":
            env.pop(key, None)
    env.setdefault("ANTHROPIC_API_KEY", env.get("ANTHROPIC_AUTH_TOKEN", "cc-setup-proxy"))
    return env


@pytest.mark.parametrize("plan_mode", [True, False])
@pytest.mark.parametrize("effort", [None, "high", "none", " XHigh "])
def test_host_argv_env_cwd_match_the_retired_backend(tmp_path, monkeypatch, plan_mode, effort) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("CLAUDE_EFFORT", "max")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/cfg/claude-proxy")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    calls = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: calls.append((argv, kw)) or CliOutcome(0, JSON_RESULT))
    editor = _host(bin="/opt/claude", effort=effort)
    ws = tmp_path / "eval_dir"
    result = editor.edit("the prompt", ws, plan_mode=plan_mode, model=MODEL,
                         extra_args=["--x"], log_path=tmp_path / "logs" / "a.log")
    assert result.ok and result.text == "the answer"
    (argv, kw), = calls
    norm = (effort or "").strip().lower()
    main = _main_argv("/opt/claude", "the prompt", MODEL, plan_mode,
                      norm if norm and norm != "none" else None, ["--x"])
    # The only allowed difference: the prompt leaves argv for stdin.
    main.remove("the prompt")
    assert argv == main
    assert "--bare" not in argv and "--strict-mcp-config" not in argv
    assert kw["prompt"] == "the prompt"
    assert kw["cwd"] == ws and not ws.exists()      # same cwd, not created (as before)
    assert kw["env"] == _main_env(dict(os.environ))
    assert "CLAUDECODE" not in kw["env"] and "CLAUDE_EFFORT" not in kw["env"]
    assert kw["env"]["CLAUDE_CONFIG_DIR"] == "/cfg/claude-proxy"
    assert kw["env"]["ANTHROPIC_API_KEY"] == "tok"
    assert kw["redact"] == []
    assert kw["timeout_s"] == 1800


def test_host_invalid_effort_fails_like_the_retired_backend(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned"))
    result = _host(bin="/opt/claude", effort="minimal").edit("p", tmp_path, model=MODEL)
    assert result.exit_code == 2
    assert result.error == "claude_code.reasoning_effort 'minimal' invalid; choose low|medium|high|xhigh|max"


def test_host_missing_binary_is_127(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "_default_bin", lambda: None)
    result = _host().edit("p", tmp_path, model=MODEL, log_path=tmp_path / "l" / "a.log")
    assert result.exit_code == 127 and "Claude Code not found" in result.error
    assert (tmp_path / "l").is_dir()


def test_host_errors_follow_the_retired_backend(tmp_path, monkeypatch) -> None:
    outs = {
        "err": CliOutcome(0, json.dumps({"type": "result", "is_error": True, "result": "x"})),
        "exit": CliOutcome(3, "boom", error="exit 3"),
        "exit_text": CliOutcome(3, JSON_RESULT, error="exit 3"),
        "timeout": CliOutcome(124, "", error="timeout after 5s"),
    }
    got = {}
    for name, out in outs.items():
        monkeypatch.setattr(cc, "run_cli", lambda argv, _o=out, **kw: _o)
        got[name] = _host(bin="/opt/claude").edit("p", tmp_path, model=MODEL, timeout_s=5)
    assert (got["err"].exit_code, got["err"].error) == (0, "claude reported is_error")
    assert (got["exit"].exit_code, got["exit"].error) == (3, "Claude Code exited 3: boom")
    # A non-zero exit with a result text: the text is kept and no error is invented (as before).
    assert (got["exit_text"].exit_code, got["exit_text"].error, got["exit_text"].text) == (3, None, "the answer")
    assert (got["timeout"].exit_code, got["timeout"].error) == (124, "Claude Code proposer timed out after 5s")


def test_host_does_not_retry_by_default(tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: calls.append(1) or CliOutcome(1, "429 rate limit", error="exit 1"))
    result = _host(bin="/opt/claude").edit("p", tmp_path, model=MODEL)
    assert len(calls) == 1 and result.exit_code == 1


def test_host_env_file_and_base_url_are_opt_in(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:18")
    calls = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: calls.append(kw) or CliOutcome(0, JSON_RESULT))
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda url, timeout: _Resp(200))
    _host(bin="/opt/claude").edit("p", tmp_path, model=MODEL)
    _host(bin="/opt/claude", env_file=str(_env_file(tmp_path))).edit("p", tmp_path, model=MODEL)
    _host(bin="/opt/claude", env_file=str(_env_file(tmp_path)), base_url="http://127.0.0.1:28092").edit(
        "p", tmp_path, model=MODEL)
    assert calls[0]["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18" and calls[0]["redact"] == []
    assert calls[1]["env"]["ANTHROPIC_BASE_URL"] == BASE and calls[1]["env"]["ANTHROPIC_API_KEY"] == KEY
    assert sorted(calls[1]["redact"]) == sorted([BASE, KEY])
    assert calls[2]["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:28092"
    assert os.environ["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18"


def test_host_usage_is_four_buckets(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))
    usage = _host(bin="/opt/claude").edit("p", tmp_path, model=MODEL).usage
    assert usage == {"prompt": 64, "completion": 9, "total": 73,
                     "input_uncached": 11, "cache_read": 50, "cache_write": 3}
    assert usage["prompt"] == usage["input_uncached"] + usage["cache_read"] + usage["cache_write"]


def test_parse_stream_reads_a_pretty_printed_json_result() -> None:
    st = cc.parse_stream(json.dumps(json.loads(JSON_RESULT), indent=2))
    assert st.final_text() == "the answer" and st.usage.cache_read == 50


# --- optional /health preflight -------------------------------------------------------


class _Resp:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_health_check_auto_skips_without_a_base_url(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda *a, **k: pytest.fail("probed"))
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))
    assert _host(bin="/opt/claude").edit("p", tmp_path, model=MODEL).ok


def test_health_check_when_configured(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:28093/")
    seen = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))

    def up(url, timeout):
        seen.append(url)
        return _Resp(200)

    monkeypatch.setattr(cc.urllib.request, "urlopen", up)
    assert _host(bin="/opt/claude", health_check=True).edit("p", tmp_path, model=MODEL).ok
    assert seen == ["http://127.0.0.1:28093/health"]

    def down(url, timeout):
        raise OSError("refused")

    monkeypatch.setattr(cc.urllib.request, "urlopen", down)
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned past a failed preflight"))
    result = _host(bin="/opt/claude", health_check=True).edit("p", tmp_path, model=MODEL)
    assert result.exit_code == 127 and "unreachable" in result.error and "28093" not in result.error
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    result = _host(bin="/opt/claude", health_check=True).edit("p", tmp_path, model=MODEL)
    assert result.exit_code == 127 and "no base URL" in result.error
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda url, timeout: _Resp(503))
    assert "HTTP 503" in cc.preflight_health("http://127.0.0.1:1")


@pytest.mark.parametrize("value", [None, "auto"])
def test_health_check_auto_probes_a_known_base_url(tmp_path, monkeypatch, value) -> None:
    # Inherited ANTHROPIC_BASE_URL: probed by default, as MAIN's cc_setup preflight did.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:28093")
    seen = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda url, timeout: seen.append(url) or _Resp(200))
    kw = {} if value is None else {"health_check": value}
    assert _host(bin="/opt/claude", **kw).edit("p", tmp_path, model=MODEL).ok
    assert seen == ["http://127.0.0.1:28093/health"]
    # base_url config is a known base too.
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    seen.clear()
    assert _host(bin="/opt/claude", base_url="http://127.0.0.1:28094", **kw).edit(
        "p", tmp_path, model=MODEL).ok
    assert seen == ["http://127.0.0.1:28094/health"]
    # An unreachable known base fails the stage before spawning.
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned past a failed preflight"))
    result = _host(bin="/opt/claude", base_url="http://127.0.0.1:28094", **kw).edit("p", tmp_path, model=MODEL)
    assert result.exit_code == 127 and "unreachable" in result.error


@pytest.mark.parametrize("value", [False, "false", "off"])
def test_health_check_false_disables_the_preflight(tmp_path, monkeypatch, value) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:28093")
    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda *a, **k: pytest.fail("probed"))
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))
    assert _host(bin="/opt/claude", health_check=value).edit("p", tmp_path, model=MODEL).ok


def test_health_mode_values() -> None:
    assert [cc.health_mode(v) for v in (None, "auto", "AUTO", "x")] == ["auto"] * 4
    assert [cc.health_mode(v) for v in (True, "true", "on")] == ["on"] * 3
    assert [cc.health_mode(v) for v in (False, "false", "off")] == ["off"] * 3


# --- entry points ---------------------------------------------------------------------


def _fake_claude(tmp_path: Path) -> Path:
    """A fake ``claude`` on PATH that records argv/stdin/cwd/env and prints a json result."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "claude"
    rec = tmp_path / "rec.json"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        f"open({str(rec)!r}, 'w').write(json.dumps({{'argv': sys.argv[1:], 'stdin': sys.stdin.read(),\n"
        "    'cwd': os.getcwd(), 'env': dict(os.environ)}))\n"
        f"print({JSON_RESULT!r})\n"
    )
    fake.chmod(0o755)
    return rec


def test_meta_agent_claude_code_dispatches_to_the_editor(tmp_path, monkeypatch) -> None:
    from beagle.algorithms.darwinx.vendor.evolve import dotenv_loader, meta_agent, run_config
    from beagle.algorithms.darwinx.vendor.evolve.cursor_agent import CursorResult

    rec = _fake_claude(tmp_path)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("META_AGENT", "claude_code")
    monkeypatch.setenv("CLAUDECODE", "1")
    config = tmp_path / "campaign.yaml"
    config.write_text("claude_code:\n  model: claude-opus-4-8\n  reasoning_effort: low\n")
    monkeypatch.setattr(run_config, "DEFAULT_CONFIG_PATH", config)
    monkeypatch.setattr(meta_agent, "_resolve_editor", lambda: None)
    loaded = []
    monkeypatch.setattr(dotenv_loader, "ensure_loaded", lambda: loaded.append(1) or False)
    ws = tmp_path / "eval_dir" / "workspace"
    ws.mkdir(parents=True)
    log = tmp_path / "cursor_logs" / "iter_1_analyze.log"
    assert meta_agent.active_backend() == "claude_code"
    out = meta_agent.run("analyze this", workspace=ws, log_path=log, model="claude-opus-4-8",
                         plan_mode=True, timeout_s=60, reasoning_effort="high")
    assert isinstance(out, CursorResult)
    assert (out.text, out.exit_code, out.error, out.raw_log_path) == ("the answer", 0, None, log)
    assert out.usage["cache_read"] == 50
    seen = json.loads(rec.read_text())
    assert loaded == [1]                                  # .env loaded first, as before
    assert seen["stdin"] == "analyze this"
    assert seen["argv"] == ["-p", "--output-format", "json", "--model", "claude-opus-4-8",
                            "--permission-mode", "plan", "--effort", "high"]
    assert os.path.realpath(seen["cwd"]) == os.path.realpath(ws)
    assert "CLAUDECODE" not in seen["env"]
    assert log.read_text().strip() == JSON_RESULT


def test_claude_code_yaml_block_reaches_the_editor(tmp_path, monkeypatch) -> None:
    from beagle.algorithms.darwinx.vendor.evolve import dotenv_loader, meta_agent, run_config

    config = tmp_path / "campaign.yaml"
    config.write_text(
        "claude_code:\n  model: claude-opus-5-5\n  reasoning_effort: max\n"
        "  base_url: http://127.0.0.1:28092\n  health_check: false\n  max_attempts: 2\n"
        "  sandbox: true\n  unknown: 1\n"
    )
    assert run_config.load_claude_code_config(config) == {
        "model": "claude-opus-5-5", "effort": "max", "base_url": "http://127.0.0.1:28092",
        "health_check": False, "max_attempts": 2,
    }
    assert run_config.load_claude_code_model(config) == "claude-opus-5-5"
    assert run_config.load_claude_code_effort(config) == "max"
    empty = tmp_path / "none.yaml"
    assert run_config.load_claude_code_model(empty) == run_config.DEFAULT_CLAUDE_CODE_MODEL == cc.DEFAULT_MODEL
    assert run_config.load_claude_code_effort(empty) is None

    built = []
    real = cc.ClaudeCodeAgent.edit

    def spy(self, *a, **k):
        built.append(dict(self.config))
        return real(self, *a, **k)

    monkeypatch.setattr(run_config, "DEFAULT_CONFIG_PATH", config)
    monkeypatch.setattr(meta_agent, "_resolve_editor", lambda: None)
    monkeypatch.setenv("META_AGENT", "claude")
    monkeypatch.setattr(dotenv_loader, "ensure_loaded", lambda: False)
    monkeypatch.setattr(cc.ClaudeCodeAgent, "edit", spy)
    monkeypatch.setattr(cc, "_default_bin", lambda: "/opt/claude")
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: CliOutcome(0, JSON_RESULT))
    out = meta_agent.run("p", workspace=tmp_path, log_path=tmp_path / "x.log", model="claude-opus-5-5",
                         plan_mode=False, timeout_s=5, reasoning_effort="max")
    assert out.exit_code == 0
    assert built == [{"model": "claude-opus-5-5", "effort": "max", "base_url": "http://127.0.0.1:28092",
                      "health_check": False, "max_attempts": 2}]


def test_the_retired_backend_is_gone() -> None:
    import importlib
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("beagle.algorithms.darwinx.vendor.evolve.claude_code_agent")
