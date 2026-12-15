"""Steps and turns from both harness traces land on the result record."""

from __future__ import annotations

import json

from beagle.benchmarks.osworld_v2 import _trace_usage, _write_task_record
from beagle.types import RolloutStatus, TaskResult


def test_cost_and_opengcua_num_turns(tmp_path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "harness_trace.json").write_text(
        json.dumps({"cost": {"steps": 12, "turns": 40}}),
        encoding="utf-8",
    )
    assert _trace_usage(state) == (12, 40)

    open_dir = tmp_path / "open"
    open_dir.mkdir()
    (open_dir / "harness_trace.json").write_text(
        json.dumps({"num_turns": 7}),
        encoding="utf-8",
    )
    assert _trace_usage(open_dir) == (7, 7)


def test_result_json_records_steps_and_turns(tmp_path) -> None:
    native = tmp_path / "native" / "001"
    native.mkdir(parents=True)
    (native / "harness_trace.json").write_text(
        json.dumps({"cost": {"steps": 3, "turns": 9}}),
        encoding="utf-8",
    )
    result = TaskResult(
        task_id="001",
        benchmark="osworld-v2",
        status=RolloutStatus.COMPLETED,
        reward=1.0,
        artifact_dir=native,
    )
    _write_task_record(result, tmp_path / "run")
    payload = json.loads((tmp_path / "run" / "osworld-v2" / "001" / "result.json").read_text())
    assert payload["steps"] == 3
    assert payload["turns"] == 9
    assert payload["num_turns"] == 9
