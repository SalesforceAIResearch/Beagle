"""R62: the suspicious-zeros lines of the task_mean gate record (core part): every 0.0 sample of a
task whose parent mean is >= 0.8, with the benchmark's ``classify_infra`` verdict, read through
``hooks.sample_scores(samples=True)``. Report only; errors are caught.

Ported from osworld-v2 (tests/unit/test_zero_table_1124.py). The per-episode details there (VM
instance, step count, runner.log errors and retries, the +-30 min window) come from OSWorld logs
and stay with the benchmark plugin."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline

PARENT = {"921": 1.0, "922": 0.9, "923": 1.0, "924": 1.0, "925": 0.6}


class CrashHooks(tm.FakeHooks):
    """``crash.json`` with a 502 -> ``proxy-502`` (an infra kind that does not void the sample)."""

    def classify_infra(self, sample_dir):
        if (Path(sample_dir) / "crash.json").is_file():
            return "proxy-502"
        return super().classify_infra(sample_dir)


def _pipe(tmp_path, hooks=None):
    job = tm.job(tmp_path / "job", {"921": [0.0, 1.0], "922": [1.0, 0.0], "923": [1.0],
                                    "925": [0.0], "924": [0.0]})
    (job / "tasks" / "924__s0" / "infra.json").write_text(json.dumps({"kind": "proxy-502"}))  # void
    p = tm.pipe(["921", "923"])
    p._hooks = hooks or tm.FakeHooks()
    p._parent_ksample_scores = lambda t: ([PARENT[t]] * 5, "x")
    return p, job


def test_a_zero_on_a_strong_parent_task_gets_one_row(tmp_path, caplog) -> None:
    p, job = _pipe(tmp_path)
    with caplog.at_level(logging.INFO):
        lines = p._suspicious_zero_lines(job, ["921", "923"])
    assert lines == ["suspicious zeros: 1 (0.0 on a task with parent mean >= 0.8)",
                     "zero 921__s0 parent_mean=1.00 -> unexplained zero"]
    assert "[gate] zero 921__s0 parent_mean=1.00 -> unexplained zero" in caplog.text
    assert p._zero_rows == [{"task": "921", "sample": "921__s0", "parent_mean": 1.0,
                             "verdict": "unexplained zero"}]


def test_low_parent_mean_unlisted_and_void_samples_get_no_row(tmp_path) -> None:
    p, job = _pipe(tmp_path)
    assert p._suspicious_zero_lines(job, ["925", "924"]) == ["suspicious zeros: none"]
    assert [r["sample"] for r in (p._suspicious_zero_lines(job, ["921", "922"]) and p._zero_rows)] == \
        ["921__s0", "922__s1"]


def test_an_infra_kind_names_the_kind(tmp_path) -> None:
    p, job = _pipe(tmp_path, CrashHooks())
    (job / "tasks" / "922__s1" / "crash.json").write_text("{}")
    p._suspicious_zero_lines(job, ["922"])
    assert p._zero_rows[0]["verdict"] == "infra: proxy-502"


def test_a_failing_hook_is_reported_not_raised(tmp_path) -> None:
    class Broken(tm.FakeHooks):
        def sample_scores(self, job_dir, *, samples=False):
            raise OSError("disk gone")
    p, job = _pipe(tmp_path, Broken())
    assert p._suspicious_zero_lines(job, ["921"]) == ["suspicious zeros: not computed (OSError: disk gone)"]
    assert p._zero_rows == []


def test_the_gate_record_and_tasks_json_carry_the_table(tmp_path) -> None:
    p, job = _pipe(tmp_path)
    written = {}
    p._write_stage = lambda name, text: written.__setitem__(name, text)
    p._parent_ksample_pass_rate = lambda t: (1.0, PARENT[t], "x")
    outcome = tm.outcome({"921": [0.0, 1.0], "923": [1.0]})
    outcome.mini_eval_job_dir = str(job)
    p._write_gate_report(1, outcome, ["923"])
    assert "zero 921__s0 parent_mean=1.00 -> unexplained zero" in written["iter_1_gate.txt"]

    class Report(tm.FakeHooks):
        def tasks_report(self, **ctx):
            return {"tasks": {"921": {}, "923": {}}}
    p._hooks = Report()
    p.cfg.reports_root = str(tmp_path / "reports")
    p._lineage_root_commit = lambda: ""
    p._lineage_heldout = list
    p._write_tasks_report()
    body = json.loads((tmp_path / "reports" / "TASKS.json").read_text())
    assert body["tasks"]["921"]["suspicious_zeros"][0]["sample"] == "921__s0"
    assert "suspicious_zeros" not in body["tasks"]["923"]


class SignalHooks(tm.FakeHooks):
    """Sample rows that carry a display-only signal (a benchmark's R69 ``signals``)."""

    def sample_scores(self, job_dir, *, samples=False):
        out = super().sample_scores(job_dir, samples=samples)
        if samples:
            for rows in out.values():
                for row in rows:
                    if row["sample"] == "921__s0":
                        row["signals"] = ["vm-connection"]
        return out


def test_display_signals_are_shown_never_a_verdict(tmp_path) -> None:
    """R62: a row's display signal is appended to its line and kept on the row; the verdict
    stays the classify_infra one. R66: the signal is named inline; the errors count stays the
    classify_infra hits."""
    from types import SimpleNamespace
    p, job = _pipe(tmp_path, SignalHooks())
    lines = p._suspicious_zero_lines(job, ["921"])
    assert lines[1] == "zero 921__s0 parent_mean=1.00 -> unexplained zero [vm-connection (display only)]"
    assert p._zero_rows[0]["verdict"] == "unexplained zero"
    assert p._zero_rows[0]["signals"] == ["vm-connection"]
    p.cfg.rerun_allzero_parent_min = 0.8
    zeros = tm.job(tmp_path / "zeros", {"921": [0.0, 0.0]})
    p._run_mini_eval = lambda tasks, **kw: SimpleNamespace(job_dir=None)
    _r, out = p._rerun_suspected_infra(zeros, ["921"], parent_mean_of=lambda t: 1.0, iteration=1,
                                       suffix="_rerun_infra")
    assert "errors: 0" in out[0]
    assert out[0].endswith("; display-only signals: 921__s0 vm-connection")
