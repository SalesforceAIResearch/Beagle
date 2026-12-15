"""The EvolveHooks protocol: every default is a no-op or identity, and an override is reachable.

No DarwinX code calls these yet; this pins the contract a benchmark plugin implements.
"""
from __future__ import annotations

import json
from pathlib import Path

from beagle.benchmarks.base import Benchmark, EvolveHooks, LintViolation, write_result_json
from beagle.rollout.run_record import per_task_row
from beagle.types import RolloutStatus, TaskResult


class _Bench(Benchmark):
    name = "fx-bench"

    def source(self):  # pragma: no cover - not used
        raise NotImplementedError

    def harness(self, env_import_path=None):  # pragma: no cover - not used
        raise NotImplementedError

    def grader(self):  # pragma: no cover - not used
        raise NotImplementedError


class _Hooks(EvolveHooks):
    def related_apps(self, task_id: str) -> list[str]:
        return ["fx-app"] if task_id == "t-1" else []

    def base_task_id(self, task_id: str) -> str:
        return task_id.split("__", 1)[0]

    def edit_lint(self, diff_text, claimed_instructions):
        return [LintViolation(kind="fx", pattern="x", file="a.md", line="+x")] if "x" in diff_text else []


class _HookedBench(_Bench):
    def evolve_hooks(self) -> EvolveHooks:
        return _Hooks()


def test_every_default_is_a_noop_or_identity(tmp_path: Path) -> None:
    h = _Bench().evolve_hooks()
    assert type(h) is EvolveHooks
    assert h.edit_lint("diff --git a/x b/x\n+x\n", {"t-1": "do x"}) == []
    assert h.lint_rules_text(tmp_path) == ""
    assert h.related_apps("t-1") == []
    assert h.classify_infra(tmp_path) is None
    assert h.sample_scores(tmp_path) == {}
    assert h.tasks_report(claimed=["t-1"], node="n") == {}
    for block in ("teacher", "failing", "self_contrast", "repair", "trace_stats"):
        assert h.proposer_traces(block, task="t-1") == ""
    assert h.env_gate(tmp_path, tmp_path / "env") is None
    assert h.base_task_id("t-1__sample3") == "t-1__sample3"
    assert h.run_identity(job_dir=tmp_path) == {} and h.run_identity(config={"model": {}}) == {}


def test_run_identity_takes_keyword_arguments_only(tmp_path: Path) -> None:
    import pytest
    with pytest.raises(TypeError):
        EvolveHooks().run_identity(tmp_path)  # type: ignore[misc]


def test_a_subclass_override_is_reached_through_evolve_hooks() -> None:
    h = _HookedBench().evolve_hooks()
    assert h.related_apps("t-1") == ["fx-app"]
    assert h.base_task_id("t-1__sample3") == "t-1"
    assert h.edit_lint("+x", {}) == [LintViolation(kind="fx", pattern="x", file="a.md", line="+x")]
    # Methods the subclass does not override keep the no-op default.
    assert h.classify_infra("/nonexistent") is None
    assert h.proposer_traces("teacher") == ""


def _result(task_id: str, reward: float | None, d: Path, *, error: str | None = None) -> TaskResult:
    return TaskResult(task_id=task_id, benchmark="fx-bench", status=RolloutStatus.COMPLETED,
                      resolved=bool(reward and reward >= 1.0), reward=reward, error=error,
                      artifact_dir=d)


def test_sample_scores_default_reads_the_taskresult_shape(tmp_path: Path) -> None:
    job = tmp_path / "job"
    results = [
        _result("t-1", 1.0, job / "fx-bench" / "t-1__0"),
        _result("t-1", 0.0, job / "fx-bench" / "t-1__1"),
        _result("t-1", 0.5, job / "fx-bench" / "t-1__2"),
        _result("t-2", 1.0, job / "fx-bench" / "t-2__0"),
        _result("t-3", None, job / "fx-bench" / "t-3__0", error="sandbox died"),
    ]
    for r in results:
        write_result_json(r)
    rows = [per_task_row(r, benchmark="fx-bench") for r in results]
    want: dict[str, list[float]] = {}
    for row in rows:
        if row["reward"] is not None:
            want.setdefault(row["task_id"], []).append(float(row["reward"]))
    got = EvolveHooks().sample_scores(job)
    assert got == want == {"t-1": [1.0, 0.0, 0.5], "t-2": [1.0]}


def test_sample_scores_default_skips_unreadable_rows(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "result.json").write_text("{not json")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "result.json").write_text('{"reward": 1.0}')  # no task_id
    assert EvolveHooks().sample_scores(tmp_path) == {}


def test_lint_violation_matches_the_layer2_violation_fields() -> None:
    import dataclasses

    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    from evolve.generalization import Violation
    ours = [(f.name, str(f.type)) for f in dataclasses.fields(LintViolation)]
    theirs = [(f.name, str(f.type)) for f in dataclasses.fields(Violation)]
    assert ours == theirs
    assert LintViolation(kind="k", pattern="p").file is None


def _trial(job: Path, trial: str, payload: dict) -> None:
    d = job / "terminal-bench" / trial
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps(payload))


def test_sample_scores_default_reads_the_harbor_trial_shape(tmp_path: Path) -> None:
    """The per-trial shape harbor/pier jobs write, keyed the way the DarwinX bridge keys it."""
    job = tmp_path / "job"
    _trial(job, "fix-git__a1", {"task_name": "org/fix-git", "trial_name": "fix-git__a1",
                                "verifier_result": {"rewards": {"reward": 1.0}}})
    _trial(job, "fix-git__b2", {"task_name": "org/fix-git", "trial_name": "fix-git__b2",
                                "verifier_result": {"rewards": {"reward": 0.0}}})
    # No task_name: the task comes from the trial name.
    _trial(job, "build-ext__c3", {"trial_name": "build-ext__c3",
                                  "verifier_result": {"rewards": {"reward": 0.25}}})
    # Never graded: an exception, or no rewards block. Not a zero.
    _trial(job, "fix-git__d4", {"task_name": "org/fix-git", "trial_name": "fix-git__d4",
                                "exception_info": {"exception_type": "TimeoutError"},
                                "verifier_result": {"rewards": {"reward": 0.0}}})
    _trial(job, "build-ext__e5", {"task_name": "org/build-ext", "trial_name": "build-ext__e5",
                                  "verifier_result": None})
    # The job-level result.json (no trial fields, no task_id) is not a sample.
    (job / "result.json").write_text(json.dumps({"id": "job", "stats": {"n_trials": 5}}))
    assert EvolveHooks().sample_scores(job) == {"fix-git": [1.0, 0.0], "build-ext": [0.25]}


def test_sample_scores_default_agrees_with_the_bridge_on_harbor_trials(tmp_path: Path) -> None:
    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    from evolve import beagle_bridge
    run = tmp_path / "run"
    for i, (task, reward) in enumerate([("a", 1.0), ("a", 0.0), ("b", 0.5), ("c", 1.0)]):
        _trial(run, f"{task}__{i}", {"task_name": f"org/{task}", "trial_name": f"{task}__{i}",
                                     "verifier_result": {"rewards": {"reward": reward}}})
    want, unmeasured = beagle_bridge.parse_run(run, "terminal-bench")
    assert unmeasured == 0
    assert EvolveHooks().sample_scores(run) == want
