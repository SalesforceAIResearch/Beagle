"""A trace-stats file that cannot be written rejects the iteration.

Ported from osworld-v2's test_trace_stats_fail_closed_1121, adapted: the stats text comes from
``hooks.proposer_traces("trace_stats")`` (osworld-v2: its plugin's ``format_trace_stats``); the
iteration runs with ``proposer_sandbox`` on, as in osworld-v2, through the golden harness's
pipeline. Stats on needs ``failing_claimed_traces`` (``_trace_stats_on``).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.unit import sandbox_support as ss


class _Stats(ss.SandboxHooks):
    def __init__(self, body=None, boom: bool = False) -> None:
        super().__init__(lanes=ss.LANES)
        self.body, self.boom = body, boom

    def proposer_traces(self, block, **ctx):
        if block == "trace_stats" and self.boom:
            raise RuntimeError("stats down")
        return self.body if block == "trace_stats" else ""


def _pipe(tmp_path: Path, hooks):
    monet, _ = ss.evolvee(tmp_path)
    pipe = ss.iteration_pipe(tmp_path, monet, hooks=hooks, failing_claimed_traces=True)
    stage = pipe.pipeline_log_dir
    pipe._write_stage = lambda name, body: (stage / name).write_text(body)
    return pipe, monet, stage


def test_failed_stats_return_false_and_reject(tmp_path) -> None:
    pipe, _monet, stage = _pipe(tmp_path, _Stats(boom=True))
    assert pipe._write_trace_stats(1, "prompt", SimpleNamespace(usage={})) is False
    assert (stage / "iter_1_trace_stats.txt").read_text() == "trace stats failed: RuntimeError\n"
    outcome = SimpleNamespace()
    assert pipe._stop_for_trace_stats(1, outcome) is True
    assert outcome.reason == "trace_stats_failed"
    assert pipe.decisions == ["reject trace_stats_failed"]


def test_written_stats_do_not_stop(tmp_path) -> None:
    pipe, _monet, stage = _pipe(tmp_path, _Stats(body="stats\n"))
    assert pipe._write_trace_stats(1, "prompt", SimpleNamespace(usage={})) is True
    assert (stage / "iter_1_trace_stats.txt").read_text() == "stats\n"
    assert pipe._stop_for_trace_stats(1, SimpleNamespace()) is False


def test_iteration_stops_after_analyze_when_stats_fail(tmp_path) -> None:
    pipe, monet, _stage = _pipe(tmp_path, _Stats(boom=True))
    pipe._render_analyze_prompt = lambda i, logs: "analyze"
    stages: list[str] = []
    pipe._run_proposer = ss.proposer(monet, stages)
    outcome = pipe._run_iteration(1)
    assert stages == ["analyze"]
    assert pipe.decisions == ["reject trace_stats_failed"]
    assert outcome.reason == "trace_stats_failed"
    assert ss.git(monet, "status", "--porcelain") == ""


def test_iteration_stops_on_an_analyze_breach_after_the_stats(tmp_path) -> None:
    pipe, monet, stage = _pipe(tmp_path, _Stats(body="stats\n"))
    stages: list[str] = []
    pipe._run_proposer = ss.proposer(monet, stages, breach_at="analyze", breach="unaudited")
    outcome = pipe._run_iteration(1)
    assert stages == ["analyze"]
    assert (stage / "iter_1_trace_stats.txt").read_text() == "stats\n"   # written before the stop
    assert outcome.reason == "sandbox_unaudited"
