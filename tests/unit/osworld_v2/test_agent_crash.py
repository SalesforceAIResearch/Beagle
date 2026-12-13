"""A non-infra agent exception is a zero. An infra exception stays unmeasured."""
from __future__ import annotations

from types import SimpleNamespace

from beagle.benchmarks.osworld_v2.episode_infra import (
    classify_episode_infra, write_agent_crash, write_infra_marker,
)
from beagle.benchmarks import osworld_v2 as bench
from beagle.types import Task


def _quiet(monkeypatch) -> None:
    monkeypatch.setattr(bench, "_watcher", lambda: SimpleNamespace())
    monkeypatch.setattr(bench, "_flags", lambda *args, **kwargs: [])


def test_agent_crash_scores_zero(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    folder = tmp_path / "domain" / "018"
    folder.mkdir(parents=True)
    try:
        raise RuntimeError("agent died")
    except RuntimeError as exc:
        write_agent_crash(str(folder), exc, "Traceback (most recent call last):\nRuntimeError: agent died")
    assert (folder / "result.txt").read_text(encoding="utf-8").strip() == "0.0"
    payload = (folder / "crash.json").read_text(encoding="utf-8")
    assert "RuntimeError: agent died" in payload
    result = bench._outcome(Task(task_id="018", problem_statement="x", benchmark="osworld-v2"), tmp_path)
    assert result.reward == 0.0
    assert result.resolved is False
    assert result.error == "AGENT_CRASH: RuntimeError"


def test_infra_exception_stays_unmeasured(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    folder = tmp_path / "domain" / "018"
    folder.mkdir(parents=True)
    error = TypeError("screenshot is NoneType")
    assert classify_episode_infra(error, "screenshot NoneType") == "screenshot-None"
    write_infra_marker(str(folder), "screenshot-None", error)
    assert not (folder / "result.txt").exists()
    assert not (folder / "crash.json").exists()
    result = bench._outcome(Task(task_id="018", problem_statement="x", benchmark="osworld-v2"), tmp_path)
    assert result.reward is None
    assert str(result.error).startswith("INFRA:")
