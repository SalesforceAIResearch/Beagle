"""The four OSWorld-V2 overlay adapters (docs/onboarding-an-agent.md): Usage in four disjoint
buckets from each overlay's own harness_trace.json shape, ATIF agent/trajectory.json from the
runner's traj.jsonl, and the grader's unmeasured count in run.json's benchmark summary."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import beagle  # noqa: F401 — registers the agents and benchmarks
from beagle.agents.core.registry import build
from beagle.agents.core.usage import Usage
from beagle.benchmarks.osworld_v2 import _finish_episode
from beagle.benchmarks.osworld_v2.atif import write_episode_trajectory
from beagle.rollout import run_record as rr
from beagle.types import RolloutStatus, TaskResult

ANTHROPIC = {"input_tokens": 11, "output_tokens": 7, "cache_read_input_tokens": 50,
             "cache_creation_input_tokens": 3}
COST_TRACE = {"model": "m", "cost": {**ANTHROPIC, "total_tokens": 71, "turns": 2, "steps": 2},
              "events": [{"turn": 1, "usage": dict(ANTHROPIC)}]}
EVENTS_TRACE = {"model": "m", "num_turns": 2,
                "events": [{"turn": 1, **ANTHROPIC}, {"turn": 2, **ANTHROPIC}]}
S3_TRACE = {"num_turns": 3, "tokens": {"input": 20, "output": 9}, "cache_read": 40, "model": "m"}


def _episode(root: Path, trace: dict | None, *, traj: list[dict] | None = None, logs=False) -> Path:
    d = root / "native" / "tasks" / "073"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.txt").write_text("1.0\n")
    if trace is not None:
        target = d / "logs" / "harness_trace.json" if logs else d / "harness_trace.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(trace))
    if traj is not None:
        (d / "traj.jsonl").write_text("\n".join(json.dumps(r) for r in traj) + "\n")
    return d


@pytest.mark.parametrize("name", ["opengcua", "vanilla", "agent-s3"])
def test_each_overlay_is_a_white_box_evolvee(name) -> None:
    a = build(name)
    src = a.source()
    assert src.entrypoint == "harness/agent.py" and "<your-org>" in src.repo
    assert a.TRAJECTORY_FORMAT == "osworld-traj"
    with pytest.raises(NotImplementedError, match="osworld-v2 harness"):
        a.run(None, None, runtime=None)


@pytest.mark.parametrize("name,trace,want", [
    ("vanilla", COST_TRACE, Usage(11, 50, 3, 7)),
    ("opengcua", EVENTS_TRACE, Usage(22, 100, 6, 14)),
    ("agent-s3", S3_TRACE, Usage(20, 40, 0, 9)),
    ("vanilla", {"events": [{"usage": dict(ANTHROPIC)}, {"usage": dict(ANTHROPIC)}]}, Usage(22, 100, 6, 14)),
])
def test_usage_from_each_overlay_trace(tmp_path, name, trace, want) -> None:
    d = _episode(tmp_path, trace, logs=(name == "opengcua"))
    got = build(name).episode_usage(d)
    assert got == want
    tc = got.to_token_counts()
    assert tc["prompt"] == tc["input_uncached"] + tc["cache_read"] + tc["cache_write"]


@pytest.mark.parametrize("name", ["opengcua", "vanilla", "agent-s3"])
def test_a_parse_miss_is_no_usage(tmp_path, name) -> None:
    a = build(name)
    assert a.episode_usage(None) is None
    assert a.episode_usage(_episode(tmp_path, None)) is None
    (tmp_path / "native" / "tasks" / "073" / "harness_trace.json").write_text("{not json")
    assert a.episode_usage(tmp_path / "native" / "tasks" / "073") is None
    assert a.episode_usage(_episode(tmp_path / "b", {"model": "m"})) is None


def test_agent_s3_names_what_it_cannot_provide() -> None:
    assert any("cache_write" in item for item in build("agent-s3").UNPROVIDED)


TRAJ = [{"step_num": 1, "action": "pyautogui.click(1, 2)", "response": "click it", "reward": 0,
         "done": False, "info": {}, "screenshot_file": "step_1.png", "action_result": "ok"},
        {"step_num": 2, "action": {"action_type": "DONE", "items": []}, "response": "done",
         "reward": 0, "done": True, "info": {"observation": "fin"}, "screenshot_file": None}]


def test_atif_trajectory_is_valid_and_carries_the_usage(tmp_path) -> None:
    from harbor.utils.trajectory_validator import TrajectoryValidator
    d = _episode(tmp_path, COST_TRACE, traj=TRAJ)
    out = write_episode_trajectory(d, instruction="Open the file.", agent_name="vanilla",
                                   model_name="m", usage=Usage(11, 50, 3, 7))
    assert out == d / "agent" / "trajectory.json" and TrajectoryValidator().validate(str(out))
    doc = json.loads(out.read_text())
    assert [s["source"] for s in doc["steps"]] == ["user", "agent", "agent"]
    assert doc["steps"][1]["tool_calls"][0]["arguments"] == {"action": "pyautogui.click(1, 2)"}
    assert doc["steps"][2]["tool_calls"][0]["arguments"]["action_type"] == "DONE"
    assert doc["steps"][1]["observation"]["results"][0]["content"] == "ok"
    assert doc["final_metrics"]["total_prompt_tokens"] == 64 and doc["final_metrics"]["total_steps"] == 2
    assert (d / "traj.jsonl").read_text().count("\n") == 2                  # native file untouched


def test_no_traj_no_trajectory(tmp_path) -> None:
    assert write_episode_trajectory(_episode(tmp_path, None), instruction="x", agent_name="a") is None


def test_finish_episode_sets_tokens_and_writes_atif(tmp_path) -> None:
    _episode(tmp_path, EVENTS_TRACE, traj=TRAJ, logs=True)
    task = SimpleNamespace(task_id="073", instruction="Open the file.")
    result = TaskResult(task_id="073", benchmark="osworld-v2", status=RolloutStatus.COMPLETED, reward=1.0)
    _finish_episode(result, task, build("opengcua"), tmp_path / "native")
    assert result.tokens["prompt"] == 128 and result.tokens["cache_write"] == 6
    assert (tmp_path / "native" / "tasks" / "073" / "agent" / "trajectory.json").is_file()
    plain = TaskResult(task_id="073", benchmark="osworld-v2", status=RolloutStatus.COMPLETED, reward=1.0)
    _finish_episode(plain, task, SimpleNamespace(name="x"), tmp_path / "native")   # no parser
    assert not plain.tokens


def test_num_unmeasured_reaches_the_benchmark_summary(tmp_path) -> None:
    from beagle.benchmarks.osworld_v2 import OSWorldV2Grader
    results = [TaskResult(task_id="a", benchmark="osworld-v2", status=RolloutStatus.COMPLETED, reward=1.0),
               TaskResult(task_id="b", benchmark="osworld-v2", status=RolloutStatus.FAILED, reward=None,
                          error="INFRA: x")]
    report = OSWorldV2Grader().grade(results, runtime=None, run_dir=tmp_path)
    assert report.num_unmeasured == 1
    rows = [rr.per_task_row(r, benchmark="osworld-v2") for r in results]
    summary = rr.benchmark_summary(rows, score=report.score, job_dir=None, wall_time_sec=None,
                                   num_unmeasured=report.num_unmeasured)
    assert summary["num_unmeasured"] == 1
    assert "num_unmeasured" not in rr.benchmark_summary(rows, score=0.0, job_dir=None, wall_time_sec=None)
