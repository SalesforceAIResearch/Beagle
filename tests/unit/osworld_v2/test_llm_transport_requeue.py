"""The runner's transport-exhaustion requeue matches every harness's retry-exhausted error.

Evidence: L3 Phase B (2026-12-15). Seven K episodes crashed in an 82 s window with opengcua's
``RuntimeError: model request failed after 3 attempts`` (socket read). The runner matched only
``Anthropic API failed too many times``, so they were scored 0.0 instead of requeued.

runner.py is a script (importing it parses argv), so the matcher is compiled out of the file,
as in test_runner_stall_watchdog.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[3] / "beagle" / "benchmarks" / "osworld_v2" / "runner.py"
SOURCE = RUNNER.read_text(encoding="utf-8")
_NAMES = {
    "_LLM_TRANSPORT_MARK",
    "_LLM_RETRY_EXHAUSTED_RE",
    "_GENERIC_RETRY_EXHAUSTED_RE",
    "_SOCKET_TRANSPORT_RE",
    "_llm_transport_exhausted",
}


def _load():
    tree = ast.parse(SOURCE)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _NAMES:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in _NAMES for t in node.targets
        ):
            keep.append(node)
    ns = {"os": os, "re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(RUNNER), "exec"), ns)
    assert _NAMES <= set(ns), _NAMES - set(ns)
    return ns


NS = _load()
exhausted = NS["_llm_transport_exhausted"]

SOCKET_TB = (
    "Traceback (most recent call last):\n"
    '  File "ssl.py", line 1134, in read\n'
    "    return self._sslobj.read(len, buffer)\n"
    "ConnectionResetError: [Errno 104] Connection reset by peer\n"
    "\nThe above exception was the direct cause of the following exception:\n\n"
)


def _eval_log(tmp_path, text):
    (tmp_path / "eval.log").write_text(text, encoding="utf-8")
    return str(tmp_path)


# --- the three message forms ----------------------------------------------------------------

def test_anthropic_form_after_attempt_12(tmp_path):
    d = _eval_log(tmp_path, "... Anthropic API error (attempt 12/12) ...\n")
    err = RuntimeError("Anthropic API failed too many times")
    assert exhausted(err, "", d) is True


def test_opengcua_form(tmp_path):
    err = RuntimeError("model request failed after 3 attempts")
    tb = SOCKET_TB + "RuntimeError: model request failed after 3 attempts\n"
    assert exhausted(err, tb, str(tmp_path)) is True
    # the traceback tail recorded in crash.json may not carry the cause
    assert exhausted(err, "RuntimeError: model request failed after 3 attempts\n", None) is True


@pytest.mark.parametrize("message", [
    "request failed after 5 retries",
    "LLM call failed after 4 attempts",
    "retries exhausted calling the model",
])
def test_generic_form_with_socket_cause(tmp_path, message):
    err = RuntimeError(message)
    assert exhausted(err, SOCKET_TB + f"RuntimeError: {message}\n", str(tmp_path)) is True


# --- what stays a measured crash ------------------------------------------------------------

def test_anthropic_form_without_attempt_12_is_not_requeued(tmp_path):
    d = _eval_log(tmp_path, "... Anthropic API error (attempt 3/12) ...\n")
    assert exhausted(RuntimeError("Anthropic API failed too many times"), "", d) is False


def test_generic_retries_without_socket_cause_is_not_requeued(tmp_path):
    err = RuntimeError("request failed after 5 retries")
    tb = "ValueError: bad JSON in tool call\nRuntimeError: request failed after 5 retries\n"
    assert exhausted(err, tb, str(tmp_path)) is False


def test_bare_connection_reset_is_not_requeued(tmp_path):
    err = ConnectionResetError(104, "Connection reset by peer")
    assert exhausted(err, SOCKET_TB, str(tmp_path)) is False


def test_guest_max_retries_is_not_requeued(tmp_path):
    msg = "HTTPConnectionPool(host='guest', port=5000): Max retries exceeded with url: /screenshot"
    err = ConnectionError(msg)
    assert exhausted(err, SOCKET_TB + msg, str(tmp_path)) is False


def test_permission_403_is_not_requeued(tmp_path):
    err = RuntimeError("Error code: 403 - team not allowed to access model")
    assert exhausted(err, "", str(tmp_path)) is False


# --- one requeue path -----------------------------------------------------------------------

def test_single_requeue_call_site():
    calls = re.findall(r"_llm_transport_exhausted\(", SOURCE)
    assert len(calls) == 2  # the definition and the one branch that requeues
    branch = SOURCE[SOURCE.index("elif _llm_transport_exhausted("):]
    assert branch.split("else:", 1)[0].count("_requeue_llm_transport(") == 1
