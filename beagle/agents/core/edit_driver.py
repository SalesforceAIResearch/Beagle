"""Shared subprocess primitive for coding-agent editors.

An :class:`~beagle.agents.core.base.Editor` drives a headless coding CLI (cursor-agent,
claude, monet.js …) as a subprocess. The lifecycle is identical across backends — spawn,
feed the prompt on **stdin** (not argv, to dodge the ~128 KB argv cap), enforce a timeout by
killing the whole **process group** (so tool-spawned children die too), and report a plain
outcome. Only the argv construction + stream parsing differ, and those live in each editor's
``edit()``. This module owns the lifecycle so every editor gets the same resilient behavior.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CliOutcome:
    """The result of one CLI invocation — lifecycle only, no backend parsing."""

    exit_code: int              # 0 ok · 124 timeout · 127 binary-not-found · else child exit code
    stdout: str = ""            # full captured stdout (+stderr merged) — the CLI's stream
    duration_ms: int = 0
    error: str | None = None    # a short message on any non-zero exit; None on success
    log_path: Path | None = None


def _kill_group(proc: subprocess.Popen[Any]) -> None:
    """SIGKILL the child's whole process group (kills descendants that inherit stdout)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def run_cli(
    argv: list[str],
    *,
    prompt: str,
    cwd: str | Path,
    timeout_s: float,
    log_path: str | Path | None = None,
    env: dict[str, str] | None = None,
    redact: list[str] | None = None,
) -> CliOutcome:
    """Run ``argv`` with ``prompt`` on stdin in ``cwd``; return a :class:`CliOutcome`.

    Never raises for the ordinary failure modes — a missing binary → exit 127, a timeout →
    exit 124 (after SIGKILLing the group), a spawn error → exit 1 — so the caller branches on
    ``exit_code``/``error`` instead of catching. NUL bytes in the prompt (fatal to fork/exec
    if they ever reach argv) are stripped defensively.

    ``redact`` lists secret values (a key, a relay URL) that must never reach the log or the
    returned stream: each non-empty one is replaced by ``[redacted]`` before either is written.
    """
    t0 = time.monotonic()
    prompt = (prompt or "").replace("\x00", "")

    def _elapsed() -> int:
        return int((time.monotonic() - t0) * 1000)

    try:
        proc = subprocess.Popen(
            [str(a) for a in argv], cwd=str(cwd),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True, env=env,
        )
    except FileNotFoundError:
        return CliOutcome(exit_code=127, duration_ms=_elapsed(), error=f"binary not found: {argv[0]}")
    except OSError as e:  # noqa: BLE001 — surface any spawn failure as an outcome, don't raise
        return CliOutcome(exit_code=1, duration_ms=_elapsed(), error=f"spawn failed: {e}")

    try:
        out, _ = proc.communicate(input=prompt, timeout=timeout_s)
        exit_code = proc.returncode
        error = None if exit_code == 0 else f"exit {exit_code}"
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, _ = proc.communicate()          # drain whatever was buffered before the kill
        exit_code, error = 124, f"timeout after {timeout_s}s"

    out = out or ""
    if redact:
        out = redact_text(out, redact)
        if error:
            error = redact_text(error, redact)
    path: Path | None = None
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(out)
    return CliOutcome(exit_code=exit_code, stdout=out, duration_ms=_elapsed(), error=error, log_path=path)


REDACTED = "[redacted]"


def redact_text(text: str, secrets: list[str] | None) -> str:
    """``text`` with every non-empty value in ``secrets`` replaced by ``[redacted]``.

    Longer values first, so a URL is replaced whole before any shorter value inside it.
    A URL is also redacted without its trailing slash.
    """
    values: set[str] = set()
    for raw in secrets or []:
        value = str(raw or "").strip()
        if value:
            values.add(value)
            if value.endswith("/") and len(value) > 1:
                values.add(value.rstrip("/"))
    for value in sorted(values, key=len, reverse=True):
        text = text.replace(value, REDACTED)
    return text


def _attempt_path(log_path: Path, n: int) -> Path:
    return log_path.with_name(f"{log_path.stem}.attempt{n}{log_path.suffix}")


def attempt_logs(log_path: str | Path) -> list[Path]:
    """Earlier attempts kept by :func:`keep_attempt_log`, oldest first. Excludes ``log_path``."""
    path = Path(log_path)
    found = []
    for item in path.parent.glob(f"{path.stem}.attempt*{path.suffix}"):
        middle = item.name[len(path.stem) + len(".attempt"):len(item.name) - len(path.suffix)]
        if middle.isdigit():
            found.append((int(middle), item))
    return [item for _, item in sorted(found)]


def keep_attempt_log(log_path: str | Path | None) -> Path | None:
    """Move ``log_path`` aside before a retry overwrites it.

    The log goes to ``<stem>.attempt<n><suffix>`` at the next free ``n``, so no
    attempt is ever overwritten. ``log_path`` then holds the latest attempt.
    Returns the new path, or None when there was no log.
    """
    if log_path is None:
        return None
    path = Path(log_path)
    if not path.is_file():
        return None
    taken = attempt_logs(path)
    n = 1 + max((int(p.name[len(path.stem) + len(".attempt"):len(p.name) - len(path.suffix)])
                 for p in taken), default=0)
    dest = _attempt_path(path, n)
    path.replace(dest)
    return dest


__all__ = ["REDACTED", "CliOutcome", "attempt_logs", "keep_attempt_log", "redact_text", "run_cli"]
