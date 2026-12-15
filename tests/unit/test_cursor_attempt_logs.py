"""A retried editor stage can keep every attempt's log (``edit_driver.keep_attempt_log``).

Ported from osworld-v2's test_cursor_attempt_logs, adapted: cursor keeps attempt logs only
with ``config.keep_attempt_logs`` (off by default: a retry overwrites the log, as before). The
reads-audit parts (``pipeline.load_stage_reads`` / ``sandbox.reads_report``) belong to the
sandbox commit.
"""
from __future__ import annotations

import json
import stat
import textwrap
from pathlib import Path

from beagle.agents.core.edit_driver import attempt_logs, keep_attempt_log, redact_text, run_cli
from beagle.agents.core.spec import AgentSpec
from beagle.agents.cursor import CursorAgent

READS = ["/data/tasks/task_018.py", "/sandbox/iter_1/memory/a.md", "/sandbox/iter_1/memory/b.md"]


def _read_event(path: str) -> str:
    return json.dumps({
        "type": "tool_call", "subtype": "started",
        "tool_call": {"readToolCall": {"args": {"path": path}}},
    })


def _flaky_cli(tmp_path: Path) -> Path:
    """Attempts 1 and 2 read a file and hit a rate limit; attempt 3 succeeds."""
    counter = tmp_path / "count"
    script = tmp_path / "fake-cursor"
    script.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(f'''
        import json, pathlib, sys
        sys.stdin.read()
        counter = pathlib.Path({str(counter)!r})
        n = int(counter.read_text()) + 1 if counter.exists() else 1
        counter.write_text(str(n))
        print({_read_event("PLACEHOLDER")!r}.replace("PLACEHOLDER", {READS!r}[n - 1]))
        if n < 3:
            print("attempt", n, "rate limit exceeded")
            sys.exit(1)
        print(json.dumps({{"type": "result", "result": "done"}}))
    '''))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_retries_keep_each_attempt_log(tmp_path: Path) -> None:
    agent = CursorAgent(AgentSpec(name="cursor", config={
        "bin": str(_flaky_cli(tmp_path)), "model": "m", "backoff_base_s": 0, "max_attempts": 4,
        "keep_attempt_logs": True,
    }))
    log = tmp_path / "logs" / "iter_1_analyze.log"
    result = agent.edit("look", tmp_path / "ws", log_path=log)
    assert result.ok and result.text == "done"
    kept = attempt_logs(log)
    assert [p.name for p in kept] == ["iter_1_analyze.attempt1.log", "iter_1_analyze.attempt2.log"]
    assert "attempt 1 rate limit" in kept[0].read_text() and READS[0] in kept[0].read_text()
    assert "attempt 2 rate limit" in kept[1].read_text()
    assert '"result": "done"' in log.read_text()
    assert "rate limit" not in log.read_text()


def test_cursor_default_overwrites_the_log_as_before(tmp_path: Path) -> None:
    agent = CursorAgent(AgentSpec(name="cursor", config={
        "bin": str(_flaky_cli(tmp_path)), "model": "m", "backoff_base_s": 0, "max_attempts": 4,
    }))
    log = tmp_path / "logs" / "iter_1_analyze.log"
    assert agent.edit("look", tmp_path / "ws", log_path=log).ok
    assert attempt_logs(log) == []
    assert sorted(p.name for p in log.parent.iterdir()) == ["iter_1_analyze.log"]


def test_a_single_attempt_leaves_no_attempt_files(tmp_path: Path) -> None:
    log = tmp_path / "iter_1_implement.log"
    log.write_text("only")
    assert attempt_logs(log) == []


def test_keep_attempt_log_never_overwrites(tmp_path: Path) -> None:
    log = tmp_path / "s.log"
    assert keep_attempt_log(log) is None
    assert keep_attempt_log(None) is None
    for n in range(1, 12):
        log.write_text(f"a{n}")
        assert keep_attempt_log(log).name == f"s.attempt{n}.log"
    (tmp_path / "s.attemptX.log").write_text("not an attempt")
    kept = attempt_logs(log)
    assert [p.read_text() for p in kept] == [f"a{n}" for n in range(1, 12)]
    assert not log.exists()


def test_redact_text_longest_first_and_without_trailing_slash() -> None:
    url = "http://127.0.0.1:5/secret-path/"
    text = f"a {url} b http://127.0.0.1:5/secret-path c key-1 key-12"
    out = redact_text(text, [url, "key-1", "key-12", "", None])
    assert out == "a [redacted] b [redacted] c [redacted] [redacted]"
    assert redact_text("x", None) == "x"


def test_run_cli_redacts_the_log_and_the_stream(tmp_path: Path) -> None:
    log = tmp_path / "l" / "s.log"
    out = run_cli(["/bin/sh", "-c", "cat; echo; echo token-abc >&2; exit 3"], prompt="hello token-abc",
                  cwd=tmp_path, timeout_s=30, log_path=log, redact=["token-abc"])
    assert out.exit_code == 3 and out.error == "exit 3"
    assert "token-abc" not in out.stdout and "token-abc" not in log.read_text()
    assert out.stdout.count("[redacted]") == 2
