"""Mid-episode infrastructure is unmeasured, not a failing score."""

from __future__ import annotations

import json
from pathlib import Path

from beagle.benchmarks.osworld_v2.episode_infra import (
    classify_episode_infra,
    infra_error,
    read_infra_error,
    write_infra_marker,
)


class EvaluationInfrastructureError(RuntimeError):
    pass


def test_screenshot_none_is_infra() -> None:
    error = TypeError("a bytes-like object is required, not 'NoneType'")
    trace = "File \"lib_run_single.py\", line 1586, in run_single_example\n    _f.write(obs['screenshot'])\n"
    assert classify_episode_infra(error, trace) == "screenshot-None"


def test_evaluation_infrastructure_error_is_infra() -> None:
    error = EvaluationInfrastructureError(
        "Task 089 could not connect to or operate the evaluation browser"
    )
    assert classify_episode_infra(error, "") == "EvaluationInfrastructureError"


def test_proxy_502_is_infra() -> None:
    error = RuntimeError("HTTP Error 502: Bad Gateway proxy_error:ModelDowngrade")
    assert classify_episode_infra(error, "") == "proxy-502"


def test_a_normal_task_error_is_not_infra() -> None:
    error = ValueError("Failed to execute command")
    assert classify_episode_infra(error, "traceback without screenshot") is None


def test_marker_has_no_score_and_names_the_kind(tmp_path: Path) -> None:
    error = TypeError("a bytes-like object is required, not 'NoneType'")
    write_infra_marker(str(tmp_path), "screenshot-None", error)
    assert not (tmp_path / "result.txt").exists()
    payload = json.loads((tmp_path / "infra.json").read_text())
    assert payload["kind"] == "screenshot-None"
    assert payload["error"] == infra_error("screenshot-None", error)
    assert read_infra_error(tmp_path) == payload["error"]
    assert read_infra_error(tmp_path).startswith("INFRA:")
