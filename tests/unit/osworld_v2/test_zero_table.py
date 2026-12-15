"""R62: the suspicious-zeros table (gate record, run.log, TASKS.json)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from beagle.benchmarks.osworld_v2 import zero_table as zt

C = "\x1b[1;33m"


def _line(ts, level, module, proc, msg):
    return f"{C}[2026-11-24 {ts},123 \x1b[31m{level} \x1b[32m{module}/1-EnvProcess-{proc}{C}] \x1b[0m{msg}\n"


def _job(root: Path) -> Path:
    tasks = root / "native" / "agent" / "screenshot" / "m" / "tasks"
    for sample, score, steps in (("028__s0", "0.0", 3), ("030__s1", "0.0", 2), ("043__s0", "1.0", 4),
                                 ("072__s0", None, 1)):
        d = tasks / sample
        d.mkdir(parents=True)
        if score is not None:
            (d / "result.txt").write_text(score + "\n")
        (d / "traj.jsonl").write_text("{}\n" * steps)
        (d / "harness_trace.json").write_text(json.dumps({"status": "done", "reason": "finished"}))
    (tasks / "072__s0" / "infra.json").write_text(json.dumps({"infra": True, "kind": "proxy-502",
                                                              "error": "INFRA: proxy-502: X: y"}))
    log = [
        _line("01:00:00", "INFO", "manager", 1, "Waiting for instance i-aaa to be running..."),
        _line("01:00:10", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 043__s0"),
        _line("01:10:00", "INFO", "lib_run_single", 1, "Result: 1.00"),
        _line("01:10:01", "INFO", "provider", 1, "Old instance i-aaa has been terminated."),
        _line("01:10:02", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 028__s0"),
        _line("01:10:04", "INFO", "provider", 1, "Waiting for instance i-bbb to be running..."),
        _line("01:11:00", "ERROR", "setup", 1, "Attempt 1: Failed to connect, retrying. Error: x"),
        _line("01:11:05", "INFO", "setup", 1, "retry: 1/20"),
        _line("01:12:00", "ERROR", "task_028", 1, "evaluator says something; retrying"),   # never read
        _line("01:20:00", "INFO", "lib_run_single", 1, "Result: 0.00"),
        _line("01:20:01", "INFO", "manager", 1, "Waiting for instance i-ccc to be running..."),  # next ep's VM
        _line("01:00:00", "INFO", "manager", 2, "Waiting for instance i-ddd to be running..."),
        _line("01:25:00", "INFO", "runner", 2, "[EnvProcess-2][Example ID]: 030__s1"),
        _line("01:30:00", "INFO", "lib_run_single", 2, "Result: 0.00"),
        _line("02:30:00", "INFO", "runner", 2, "[EnvProcess-2][Example ID]: 072__s0"),
    ]
    (root / "native" / "runner.log").write_text("".join(log))
    return root


PARENT = {"028": 1.0, "030": 0.9, "043": 1.0, "072": 1.0}


def test_a_zero_on_a_parent_1_task_gets_one_row_with_instance_and_window_failures(tmp_path) -> None:
    rows = zt.rows(_job(tmp_path), parent_mean_of=PARENT.get, tasks=["028", "043"])
    assert len(rows) == 1
    r = rows[0]
    assert (r["sample"], r["instance"], r["steps"], r["errors"], r["retries"]) == ("028__s0", "i-bbb", 3, 1, 2)
    assert r["window_failures"] == ["030__s1 (0.0)"]          # 072__s0 (infra) started 70 min later
    assert r["verdict"] == "unexplained zero"
    lines = zt.render(rows)
    assert lines[1] == ("zero 028__s0 parent_mean=1.00 instance=i-bbb steps=3 errors=1 retries=2 "
                        "agent=done/finished window+-30m=030__s1 (0.0) -> unexplained zero")


def test_low_parent_mean_tasks_and_unlisted_tasks_get_no_row(tmp_path) -> None:
    job = _job(tmp_path)
    assert zt.rows(job, parent_mean_of={"028": 0.6}.get, tasks=["028"]) == []
    assert [r["sample"] for r in zt.rows(job, parent_mean_of=PARENT.get, tasks=["028", "030"])] == \
        ["028__s0", "030__s1"]


def test_an_infra_pattern_names_the_pattern(tmp_path) -> None:
    job = _job(tmp_path)
    d = job / "native" / "agent" / "screenshot" / "m" / "tasks" / "030__s1"
    (d / "crash.json").write_text(json.dumps({"error": "RuntimeError: HTTP Error 502: Bad Gateway",
                                              "traceback_tail": ""}))
    rows = zt.rows(job, parent_mean_of=PARENT.get, tasks=["030"])
    assert rows[0]["verdict"] == "infra: proxy-502"


def test_the_gate_record_run_log_and_tasks_json_carry_the_table(tmp_path) -> None:
    """Merged code: the gate record's R62 table is core (_suspicious_zero_lines over
    hooks.sample_scores + classify_infra); the instance / window-failure columns stay in the
    plugin's zero_table report (tested above), not in the gate record."""
    from beagle.algorithms.darwinx._launch import prepare_import_path
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    prepare_import_path()
    from evolve import pipeline
    job = _job(tmp_path / "job")
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.log = logging.getLogger("r62")
    pipe._hooks = OSWorldEvolveHooks()
    pipe._parent_ksample_scores = lambda t: ([PARENT[t]] * 5, "x")
    lines = pipe._suspicious_zero_lines(job, ["028", "043"])
    assert lines[0].startswith("suspicious zeros: 1") and lines[1].startswith("zero 028__s0 parent_mean=1.00")
    assert pipe._zero_rows[0]["sample"] == "028__s0"
    src = Path(pipeline.__file__).read_text()
    assert "lines += self._suspicious_zero_lines(outcome.mini_eval_job_dir, tasks)" in src
    assert 'entry.setdefault("suspicious_zeros", []).append(dict(row))' in src
