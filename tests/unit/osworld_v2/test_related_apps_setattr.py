"""Attributes set on the related-apps wrapper reach the harness agent.

runner.py is a script: importing it parses argv, loads .env, and opens log
files. The test compiles the two wrapper classes out of the file instead.
"""
from __future__ import annotations

import ast
import logging
import os
import time
from pathlib import Path

from beagle.benchmarks.osworld_v2.skill_resolve import skill_injection, write_skill_inject

RUNNER = Path(__file__).resolve().parents[3] / "beagle" / "benchmarks" / "osworld_v2" / "runner.py"


def _classes(*names: str) -> dict:
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    assert sorted(node.name for node in nodes) == sorted(names)
    namespace = {
        "os": os, "time": time, "logger": logging.getLogger("related-apps-test"),
        "skill_injection": skill_injection, "write_skill_inject": write_skill_inject,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace


NS = _classes("_RelatedAppsAgent", "_EpisodeWallclock")
_RelatedAppsAgent = NS["_RelatedAppsAgent"]
_EpisodeWallclock = NS["_EpisodeWallclock"]


class _Stub:
    def reset(self, *args, **kwargs):
        return None

    def predict(self, instruction, obs):
        return "ok", ["DONE"]


def test_task_current_date_set_on_the_wrapper_reaches_the_inner() -> None:
    inner = _Stub()
    wrapper = _RelatedAppsAgent(inner, ["chrome"])
    setattr(wrapper, "task_current_date", "2026-03-14")
    assert inner.task_current_date == "2026-03-14"
    assert "task_current_date" not in vars(wrapper)
    assert wrapper.task_current_date == "2026-03-14"


def test_related_apps_reach_the_harness_through_both_wrappers() -> None:
    # The runner builds _RelatedAppsAgent(_EpisodeWallclock(harness)).
    inner = _Stub()
    wrapper = _RelatedAppsAgent(_EpisodeWallclock(inner, 60), "chrome,vscode")
    setattr(wrapper, "task_current_date", "2026-03-14")
    setattr(wrapper, "related_apps", ["chrome", "vscode"])
    assert inner.task_current_date == "2026-03-14"
    assert inner.related_apps == ["chrome", "vscode"]


def test_private_state_stays_on_the_wrapper() -> None:
    inner = _Stub()
    wrapper = _RelatedAppsAgent(inner, ["chrome"])
    assert wrapper._raw_apps == ["chrome"]
    assert "_raw_apps" not in vars(inner)
    assert "_inner" not in vars(inner)
