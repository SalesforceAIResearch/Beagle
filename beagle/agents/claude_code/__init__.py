"""Claude Code — a black-box evolver.

The ``claude`` CLI used as a coding agent, analogous to :mod:`cursor`. Black-box
internals, so an :class:`Editor` only — it cannot be evolved.

Two entry points reach this editor:

- the campaign's ``evolver:`` block (``harness.name: claude-code``), built by the host;
- ``META_AGENT=claude_code`` (or ``meta_agent: claude_code``) on the standalone driver, whose
  dispatch (``vendor/evolve/meta_agent.py``) builds this editor from the ``claude_code:`` YAML
  block (``run_config.load_claude_code_config``) and adapts the result to a ``CursorResult``.

One :meth:`edit` call is one proposer stage. The prompt goes on **stdin** (``run_cli``: process
group killed on timeout, NUL bytes stripped). Two spawn shapes:

**Host** (the default, ``config.sandbox`` unset/False). The stage runs in ``workspace`` with the
parent's ``os.environ`` minus the Claude Code session variables (``CLAUDECODE``,
``CLAUDE_CODE_*``, ``CLAUDE_EFFORT``), and ``ANTHROPIC_API_KEY`` defaulted from
``ANTHROPIC_AUTH_TOKEN`` (else a placeholder) — the env the retired
``vendor/evolve/claude_code_agent.py`` built. argv::

    claude -p --output-format json --model <model>
           (--permission-mode plan | --dangerously-skip-permissions)
           [--effort low|medium|high|xhigh|max] [extra_args...]

That is the retired backend's argv with the prompt moved to stdin, nothing else (no ``--bare``,
so a ``CLAUDE_CONFIG_DIR`` settings file still applies). Optional, off unless configured: ``base_url`` (``http://127.0.0.1:<port>``
only) replaces ``ANTHROPIC_BASE_URL`` in the child env; ``env_file`` (mode 600) supplies
``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_API_KEY`` for the child and both values are redacted from
the stage log and the returned text. ``health_check`` (default ``"auto"``) preflights
``<base>/health`` (base = the child's ``ANTHROPIC_BASE_URL`` after those overrides: ``base_url``,
``env_file``, or the inherited variable) and fails the stage fast when the relay is unreachable;
``auto`` skips the preflight when no base URL is known, ``true`` requires one, ``false`` disables
it. ``max_attempts`` defaults to 1 here (no retry).

**Sandbox** (``config.sandbox: true``). The stage runs only behind the caller's
``command_prefix`` (the sandbox wrapper); a call without one is refused (exit 93). argv::

    <prefix...> claude -p --model <model> --output-format stream-json --verbose
           --permission-mode plan|acceptEdits --bare --strict-mcp-config
           --no-session-persistence [--settings {"alwaysThinkingEnabled": ..}] [--effort ..]

``env_file`` is required; its ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_API_KEY`` are set only in the
child's env (``base_url`` overrides the URL) with ``DISABLE_TELEMETRY=1`` and
``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1``, and redacted. The model the relay served
(stream ``system/init`` and ``assistant`` events) must be the requested model. Transient
failures retry with linear backoff (``max_attempts`` default 4); each earlier attempt's log is
kept as ``<stem>.attempt<n><suffix>``.

Both shapes parse the output with :func:`parse_stream` (stream-json lines or the single ``json``
result object) and normalise the result's ``usage`` into :class:`~beagle.agents.core.usage.Usage`
(Anthropic shape: cache read/write are *in addition to* ``input_tokens``).

Config knobs (``agent.config``): ``model``, ``bin``, ``effort``, ``thinking`` (on|off, sandbox),
``timeout``, ``max_attempts``, ``backoff_base_s``, ``env_file``, ``base_url``, ``health_check``,
``sandbox``, ``extra_args``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beagle.agents.core.base import Agent, Editor, EditResult
from beagle.agents.core.edit_driver import keep_attempt_log, run_cli
from beagle.agents.core.registry import register
from beagle.agents.core.usage import Usage
from beagle.types import Transparency

#: Wall clock for one ``edit()`` call, in seconds (the editor's own knob, as for cursor).
_EDIT_TIMEOUT_S = 1800
#: The model used when neither the call, the config nor the spec names one.
DEFAULT_MODEL = "claude-opus-4-8"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_SECRET_KEYS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")
_SANDBOX_ENV = {"DISABLE_TELEMETRY": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
_NO_SANDBOX = "claude-code spawn refused: no sandbox wrapper"
_MIN_PLAN_BODY_CHARS = 200
_RETRYABLE_RE = re.compile(
    r"rate.?limit|\b429\b|too many requests|overloaded|\b529\b|temporarily unavailable|"
    r"timed out|ECONNRESET|ETIMEDOUT|service unavailable|\b50[234]\b",
    re.IGNORECASE,
)


def read_env_file(path: str | Path) -> dict[str, str]:
    """``KEY=VALUE`` pairs from a mode-600 env file. Refuses a file group/other can read."""
    file = Path(os.path.expanduser(str(path)))
    mode = file.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise PermissionError(f"{file} must be mode 600")
    out: dict[str, str] = {}
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


#: The only accepted proposer base_url shape (loopback relay; logs show 127.0.0.1:<port> only).
_BASE_URL_RE = re.compile(r"http://127\.0\.0\.1:(\d{1,5})/?")


def proposer_base_url(config: dict[str, Any] | None) -> str | None:
    """The configured proposer relay URL, or None when unset. Anything but
    ``http://127.0.0.1:<port>`` is refused (the message shows no host)."""
    raw = (config or {}).get("base_url")
    if raw in (None, ""):
        return None
    text = str(raw).strip()
    match = _BASE_URL_RE.fullmatch(text)
    if not match or not 0 < int(match.group(1)) < 65536:
        raise ValueError("claude-code base_url must be http://127.0.0.1:<port>")
    return text.rstrip("/")


def relay_label(url: str) -> str:
    """``127.0.0.1:<port>`` of a :func:`proposer_base_url` value, for logs."""
    match = _BASE_URL_RE.fullmatch(str(url).strip())
    return f"127.0.0.1:{match.group(1)}" if match else "127.0.0.1:?"


def build_argv(*, bin_: str, model: str, plan_mode: bool, thinking: bool | None,
               effort: str | None, command_prefix: list[str],
               extra_args: list[str] | None = None) -> list[str]:
    """The sandbox argv of one stage: the sandbox wrapper, then ``claude -p ...``."""
    argv = list(command_prefix) + [
        bin_, "-p",
        "--model", model,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", "plan" if plan_mode else "acceptEdits",
        "--bare", "--strict-mcp-config", "--no-session-persistence",
    ]
    if thinking is not None:
        argv += ["--settings", json.dumps({"alwaysThinkingEnabled": bool(thinking)})]
    if effort:
        argv += ["--effort", str(effort)]
    return argv + list(extra_args or [])


def build_host_argv(*, bin_: str, model: str, plan_mode: bool, effort: str | None,
                    extra_args: list[str] | None = None) -> list[str]:
    """The host argv of one stage: the retired backend's argv with the prompt moved to stdin."""
    argv = [bin_, "-p", "--output-format", "json", "--model", model]
    argv += ["--permission-mode", "plan"] if plan_mode else ["--dangerously-skip-permissions"]
    if effort:
        argv += ["--effort", effort]
    return argv + list(extra_args or [])


def host_child_env(parent: dict[str, str] | None = None) -> dict[str, str]:
    """The host child env: ``parent`` (default ``os.environ``) as a fresh top-level session.

    The parent's Claude Code session variables (``CLAUDECODE``, ``CLAUDE_CODE_*``,
    ``CLAUDE_EFFORT``) are dropped: inherited, they make the child think it is a resumed/child
    session, and ``CLAUDE_EFFORT`` would override ``--effort``. ``ANTHROPIC_API_KEY`` defaults
    to ``ANTHROPIC_AUTH_TOKEN`` (else a placeholder the local relay ignores).
    """
    env = dict(os.environ if parent is None else parent)
    for key in list(env):
        if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE") or key == "CLAUDE_EFFORT":
            env.pop(key, None)
    env.setdefault("ANTHROPIC_API_KEY", env.get("ANTHROPIC_AUTH_TOKEN", "cc-setup-proxy"))
    return env


def health_mode(value: Any) -> str:
    """``health_check`` as ``"on"`` / ``"off"`` / ``"auto"`` (the default; unknown values too)."""
    if value is True or str(value).strip().lower() in ("true", "on", "yes", "1"):
        return "on"
    if value is False or str(value).strip().lower() in ("false", "off", "no", "0"):
        return "off"
    return "auto"


def preflight_health(base: str, timeout_s: float = 4.0) -> str | None:
    """An error when ``<base>/health`` is unreachable, else None. The message shows no URL."""
    if not base:
        return "claude-code health_check: no base URL (set base_url, env_file or ANTHROPIC_BASE_URL)"
    try:
        with urllib.request.urlopen(f"{base.rstrip('/')}/health", timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200) or 200)
    except Exception as exc:  # noqa: BLE001 — any failure means the relay is not usable
        return f"claude-code health_check: relay unreachable ({type(exc).__name__})"
    if 200 <= status < 500:
        return None
    return f"claude-code health_check: relay answered HTTP {status}"


def _thinking(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"on", "true", "1", "yes"}:
        return True
    if text in {"off", "false", "0", "no"}:
        return False
    raise ValueError(f"claude-code thinking must be on|off, got {value!r}")


def usage_from_stream(raw: dict[str, Any] | None) -> Usage:
    """A Claude ``result.usage`` dict → :class:`Usage`. Anthropic shape: ``cache_read_input_tokens``
    and ``cache_creation_input_tokens`` are in addition to ``input_tokens`` (fresh input)."""
    raw = raw or {}

    def _n(key: str) -> int:
        value = raw.get(key)
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0

    return Usage(input_uncached=_n("input_tokens"), cache_read=_n("cache_read_input_tokens"),
                 cache_write=_n("cache_creation_input_tokens"), output=_n("output_tokens"))


@dataclass
class _StreamState:
    assistant_text: str = ""
    result_text: str = ""
    plan_body: str | None = None
    duration_ms: int = 0
    raw_usage: dict[str, int] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    served_models: list[str] = field(default_factory=list)
    is_error: bool = False

    @property
    def usage(self) -> Usage:
        return usage_from_stream(self.raw_usage)

    def final_text(self) -> str:
        body = (self.plan_body or "").strip()
        if len(body) >= _MIN_PLAN_BODY_CHARS:
            return body
        return self.assistant_text or self.result_text


def _consume_event(state: _StreamState, evt: dict[str, Any]) -> None:
    etype = evt.get("type")
    if etype == "system" and evt.get("subtype") == "init":
        if evt.get("model"):
            state.served_models.append(str(evt["model"]))
    elif etype == "assistant":
        message = evt.get("message") or {}
        if message.get("model"):
            state.served_models.append(str(message["model"]))
        for part in message.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and part.get("text"):
                state.assistant_text = part["text"]
            elif part.get("type") == "tool_use":
                call = {"name": part.get("name"), "input": part.get("input") or {}}
                state.tool_calls.append(call)
                plan = (part.get("input") or {}).get("plan") if part.get("name") == "ExitPlanMode" else None
                if isinstance(plan, str):
                    state.plan_body = plan
    elif etype == "result":
        text = evt.get("result") or evt.get("text")
        if text:
            state.result_text = str(text)
        if evt.get("duration_ms") is not None:
            state.duration_ms = int(evt["duration_ms"])
        usage = evt.get("usage")
        if isinstance(usage, dict):
            state.raw_usage = {k: int(v) for k, v in usage.items() if isinstance(v, int)}
        state.is_error = bool(evt.get("is_error")) or evt.get("subtype") == "error" or state.is_error


def parse_stream(stdout: str) -> _StreamState:
    """Parse ``--output-format stream-json`` (one event per line) or ``json`` (one result
    object, possibly pretty-printed) output."""
    state = _StreamState()
    blob = (stdout or "").strip()
    try:
        whole = json.loads(blob) if blob else None
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict):
        _consume_event(state, whole)
        return state
    if isinstance(whole, list):
        for evt in whole:
            if isinstance(evt, dict):
                _consume_event(state, evt)
        return state
    for line in blob.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(evt, dict):
            _consume_event(state, evt)
    return state


def served_model_error(requested: str, served: list[str]) -> str | None:
    """A message when the relay served a model other than ``requested``, else None."""
    wrong = sorted({m for m in served if m != requested and not m.startswith("<")})
    if wrong:
        return f"claude-code served model {', '.join(wrong)} is not the requested {requested}"
    return None


def _default_bin() -> str | None:
    """``claude`` on PATH, else ``~/.local/bin/claude`` (the CLI's default install), else None."""
    found = shutil.which("claude")
    if found:
        return found
    fallback = os.path.expanduser("~/.local/bin/claude")
    return fallback if os.path.exists(fallback) else None


@register("claude-code")
class ClaudeCodeAgent(Agent, Editor):
    """External ``claude`` CLI — a black-box editor (evolver)."""

    transparency = Transparency.BLACK_BOX

    def _bin(self) -> str | None:
        raw = (self.config or {}).get("bin")
        if raw:
            return shutil.which(str(raw)) or str(raw)
        return _default_bin()

    def installed_version(self) -> str | None:
        """``claude --version`` (first line) of the binary :meth:`edit` runs."""
        import subprocess

        binary = self._bin()
        if binary is None:
            return None
        try:
            out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15,
                                 check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        lines = (out.stdout or "").strip().splitlines()
        return lines[0].strip() if lines else None

    def _sandboxed(self) -> bool:
        return bool((self.config or {}).get("sandbox"))

    def _model(self, model: str | None) -> str:
        cfg = self.config or {}
        return str(model or cfg.get("model")
                   or (self.spec.model.name if self.spec.model else None) or DEFAULT_MODEL)

    def _effort(self) -> str | None:
        cfg = self.config or {}
        if cfg.get("effort") is not None:
            return str(cfg["effort"])
        return self.spec.model.reasoning_effort if self.spec.model else None

    def stage_env(self, sandboxed: bool | None = None) -> tuple[dict[str, str], list[str]]:
        """The child env and the secret values to redact.

        Sandbox: ``os.environ`` plus the env file's URL/key (required) and the sandbox flags.
        Host: :func:`host_child_env`, plus the env file's URL/key only when ``env_file`` is set.
        Either way a configured ``base_url`` replaces the child's ``ANTHROPIC_BASE_URL``.
        """
        cfg = self.config or {}
        sandboxed = self._sandboxed() if sandboxed is None else sandboxed
        env_file = cfg.get("env_file")
        if sandboxed and not env_file:
            raise KeyError("claude-code sandbox needs env_file")
        env = dict(os.environ) if sandboxed else host_child_env()
        secrets: list[str] = []
        if env_file:
            values = read_env_file(env_file)
            missing = [k for k in _SECRET_KEYS if not values.get(k)]
            if missing:
                raise KeyError(f"env file lacks {', '.join(missing)}")
            for key in _SECRET_KEYS:
                env[key] = values[key]
            secrets = [values[k] for k in _SECRET_KEYS]
        base_url = proposer_base_url(cfg)
        if base_url:
            env["ANTHROPIC_BASE_URL"] = base_url     # the proposer's own relay
        if sandboxed:
            env.update(_SANDBOX_ENV)
        return env, secrets

    def edit(
        self,
        instruction: str,
        workspace: Path,
        *,
        plan_mode: bool = False,
        model: str | None = None,
        timeout_s: int | None = None,
        extra_args: list[str] | None = None,
        log_path: str | Path | None = None,
        command_prefix: list[str] | None = None,
        sandbox: bool = False,
    ) -> EditResult:
        """Run ``instruction`` in ``workspace`` via ``claude -p`` (host or sandbox shape).

        ``sandbox=True`` asks for the sandbox shape for this call (DarwinX ``proposer_sandbox``
        passes it), as ``config.sandbox`` does for every call."""
        if sandbox or self._sandboxed():
            return self._edit_sandboxed(instruction, workspace, plan_mode=plan_mode, model=model,
                                        timeout_s=timeout_s, extra_args=extra_args,
                                        log_path=log_path, command_prefix=command_prefix)
        if command_prefix:
            return EditResult(exit_code=2, error="claude-code edit(): command_prefix needs config.sandbox")
        return self._edit_host(instruction, workspace, plan_mode=plan_mode, model=model,
                               timeout_s=timeout_s, extra_args=extra_args, log_path=log_path)

    # --- host ------------------------------------------------------------------------

    def _edit_host(self, instruction: str, workspace: Path, *, plan_mode: bool, model: str | None,
                   timeout_s: int | None, extra_args: list[str] | None,
                   log_path: str | Path | None) -> EditResult:
        cfg = self.config or {}
        log = Path(log_path) if log_path is not None else None
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
        binary = self._bin()
        if binary is None:
            return EditResult(exit_code=127, log_path=log,
                              error="Claude Code not found (no `claude` on PATH or ~/.local/bin/claude)")
        try:
            env, secrets = self.stage_env()
        except (OSError, KeyError, ValueError) as exc:
            # The message names the file or the key, never a value.
            return EditResult(exit_code=2, log_path=log, error=f"claude-code edit(): {exc}")
        mode = health_mode(cfg.get("health_check", "auto"))
        base = env.get("ANTHROPIC_BASE_URL", "").strip()
        if mode == "on" or (mode == "auto" and base):
            pre = preflight_health(base)
            if pre is not None:
                return EditResult(exit_code=127, log_path=log, error=pre)
        eff = (self._effort() or "").strip().lower()
        if eff == "none":
            eff = ""
        if eff and eff not in EFFORT_LEVELS:
            return EditResult(exit_code=2, log_path=log, error=(
                f"claude_code.reasoning_effort {eff!r} invalid; choose {'|'.join(EFFORT_LEVELS)}"))
        mdl = self._model(model)
        argv = build_host_argv(bin_=binary, model=mdl, plan_mode=plan_mode, effort=eff or None,
                               extra_args=list(extra_args or []) + list(cfg.get("extra_args") or []))
        timeout = int(timeout_s or cfg.get("timeout") or _EDIT_TIMEOUT_S)
        max_attempts = max(1, int(cfg.get("max_attempts", 1)))
        backoff = float(cfg.get("backoff_base_s", 8.0))

        result: EditResult | None = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                keep_attempt_log(log)
            outcome = run_cli(argv, prompt=instruction, cwd=workspace, timeout_s=timeout,
                              log_path=log, env=env, redact=secrets)
            st = parse_stream(outcome.stdout)
            text = st.final_text()
            error = "claude reported is_error" if st.is_error else None
            exit_code = outcome.exit_code
            if exit_code == 124:
                text, error = "", f"Claude Code proposer timed out after {timeout}s"
            elif (outcome.error or "").startswith(("binary not found", "spawn failed")):
                text, exit_code = "", 1
                error = f"failed to spawn Claude Code: {outcome.error}"
            elif exit_code != 0 and not text:
                error = error or f"Claude Code exited {exit_code}: {outcome.stdout[-200:]}"
            wrong_model = served_model_error(mdl, st.served_models)
            if wrong_model:
                error, exit_code = wrong_model, exit_code or 1
            result = EditResult(
                text=text, exit_code=exit_code, usage=st.usage.to_token_counts(),
                tool_calls=st.tool_calls, duration_ms=outcome.duration_ms, error=error,
                log_path=outcome.log_path or log,
            )
            if result.ok or wrong_model or attempt == max_attempts \
                    or not _RETRYABLE_RE.search(f"{error or ''}\n{outcome.stdout[-8000:]}"):
                return result
            time.sleep(backoff * attempt)
        return result  # type: ignore[return-value]  # loop runs ≥1×

    # --- sandbox ---------------------------------------------------------------------

    def _edit_sandboxed(self, instruction: str, workspace: Path, *, plan_mode: bool,
                        model: str | None, timeout_s: int | None, extra_args: list[str] | None,
                        log_path: str | Path | None, command_prefix: list[str] | None) -> EditResult:
        if not command_prefix:
            return EditResult(exit_code=93, error=_NO_SANDBOX)
        cfg = self.config or {}
        mdl = self._model(model)
        try:
            thinking = _thinking(cfg.get("thinking"))
            env, secrets = self.stage_env(sandboxed=True)
        except (OSError, KeyError, ValueError) as exc:
            # The message names the file or the key, never a value.
            return EditResult(exit_code=2, error=f"claude-code edit(): {exc}")
        argv = build_argv(
            bin_=self._bin() or "claude", model=mdl, plan_mode=plan_mode, thinking=thinking,
            effort=self._effort(), command_prefix=list(command_prefix),
            extra_args=list(extra_args or []) + list(cfg.get("extra_args") or []),
        )
        timeout = int(timeout_s or cfg.get("timeout") or _EDIT_TIMEOUT_S)
        max_attempts = max(1, int(cfg.get("max_attempts", 4)))
        backoff = float(cfg.get("backoff_base_s", 8.0))
        Path(workspace).mkdir(parents=True, exist_ok=True)

        result: EditResult | None = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                keep_attempt_log(log_path)   # the reads audit covers every attempt
            outcome = run_cli(argv, prompt=instruction, cwd=workspace, timeout_s=timeout,
                              log_path=log_path, env=env, redact=secrets)
            st = parse_stream(outcome.stdout)
            error = outcome.error or ("claude-code stream reported is_error" if st.is_error else None)
            exit_code = outcome.exit_code or (1 if st.is_error else 0)
            wrong_model = served_model_error(mdl, st.served_models)
            if wrong_model:
                error, exit_code = wrong_model, exit_code or 1
            result = EditResult(
                text=st.final_text(), exit_code=exit_code, usage=st.usage.to_token_counts(),
                tool_calls=st.tool_calls, duration_ms=st.duration_ms or outcome.duration_ms,
                error=error, log_path=outcome.log_path,
            )
            if result.ok or wrong_model or attempt == max_attempts \
                    or not _RETRYABLE_RE.search(f"{error or ''}\n{outcome.stdout[-8000:]}"):
                return result
            time.sleep(backoff * attempt)
        return result  # type: ignore[return-value]  # loop runs ≥1×


__all__ = ["DEFAULT_MODEL", "EFFORT_LEVELS", "ClaudeCodeAgent", "build_argv", "build_host_argv",
           "health_mode", "host_child_env", "parse_stream", "preflight_health", "proposer_base_url",
           "read_env_file", "relay_label", "served_model_error", "usage_from_stream"]
