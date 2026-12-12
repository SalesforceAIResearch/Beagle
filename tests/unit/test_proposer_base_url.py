"""R35: the Claude Code proposer's own relay URL from config (``base_url``).

Ported from osworld-v2's test_proposer_base_url, adapted: the editor-level checks only. The
launcher preflight (``scripts/launch_evolve.sh`` section B2), the sandbox pass-through
(``sandbox_enter.BACKEND_ENV``) and the campaign-config checks are not part of this tree / belong
to the sandbox commit.
"""
from __future__ import annotations

import os

import pytest

import beagle.agents.claude_code as cc
from beagle.agents.core.edit_driver import CliOutcome
from tests.unit.test_claude_code_proposer import BASE, KEY, MODEL, PREFIX, SAMPLE, _editor

RELAY2 = "http://127.0.0.1:28092"


def _child_env(tmp_path, monkeypatch, **config) -> dict:
    seen = []
    monkeypatch.setattr(cc, "run_cli", lambda argv, **kw: seen.append(kw) or CliOutcome(0, SAMPLE.read_text()))
    result = _editor(tmp_path, **config).edit("p", tmp_path / "ws", model=MODEL, command_prefix=PREFIX)
    assert result.ok, result.error
    return seen[0]["env"]


def test_child_env_gets_the_config_url_and_the_parent_keeps_its_own(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:28082")
    env = _child_env(tmp_path, monkeypatch, base_url=RELAY2)
    assert env["ANTHROPIC_BASE_URL"] == RELAY2 and env["ANTHROPIC_API_KEY"] == KEY
    assert os.environ["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:28082"        # parent untouched
    assert f"ANTHROPIC_BASE_URL={BASE}" in (tmp_path / "infra-env").read_text()  # env file untouched


def test_unset_keeps_the_env_file_url(tmp_path, monkeypatch) -> None:
    assert _child_env(tmp_path, monkeypatch)["ANTHROPIC_BASE_URL"] == BASE


@pytest.mark.parametrize("bad", ["http://203.0.113.5:28092", "https://127.0.0.1:28092",
                                 "http://localhost:28092", "http://127.0.0.1:28092/x", "127.0.0.1:28092",
                                 "http://127.0.0.1:0", "http://127.0.0.1:70000"])
@pytest.mark.parametrize("sandbox", [True, False])
def test_only_a_loopback_port_is_accepted(tmp_path, monkeypatch, bad, sandbox) -> None:
    monkeypatch.setattr(cc, "run_cli", lambda *a, **k: pytest.fail("spawned"))
    editor = _editor(tmp_path, base_url=bad, bin="/opt/claude")
    editor.spec.config["sandbox"] = sandbox
    result = editor.edit("p", tmp_path, model=MODEL, command_prefix=PREFIX if sandbox else None)
    assert result.exit_code == 2 and "127.0.0.1:<port>" in result.error and "203.0.113.5" not in result.error
    assert cc.proposer_base_url({"base_url": RELAY2 + "/"}) == RELAY2
    assert cc.proposer_base_url({}) is None and cc.proposer_base_url({"base_url": ""}) is None
    assert cc.relay_label(RELAY2) == "127.0.0.1:28092"
    assert cc.relay_label("http://example.invalid") == "127.0.0.1:?"
