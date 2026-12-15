"""R30: baseline_from scores the root from a stored k-sample job; no baseline eval runs.

Ported from osworld-v2 (tests/unit/test_baseline_from_1123.py). The job's commit and protocol
come from the benchmark's ``run_identity`` hook (``tm.RunIdentityHooks`` stands in for a plugin);
sample scores and infra from ``sample_scores(samples=True)``."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx import _launch
from beagle.algorithms.darwinx import baseline_from as bf
from beagle.algorithms.darwinx.config import DarwinXConfig
from beagle.benchmarks.base import EvolveHooks
from tests.unit import task_mean_support as tm

pipeline = tm.pipeline

ROOT = "865523cc0675f7a224af3f749e2ca62d15e985e0"
TASKS = ["043", "069", "028"]
K = 5
OPTIONS = {"model": "m-1", "thinking": "off", "max_steps": 200, "agent": "harness.agent:Agent",
           "num_envs": 8}
SCORES = {"043": [1.0, 1.0, 1.0, 0.875, 0.875], "069": [1.0, 0.35, 0.53, 0.5, 0.5],
          "028": [1.0] * 5}
HOOKS = tm.RunIdentityHooks()


def _config(**options) -> dict:
    return {"model": {"name": "m-1"}, "agent": {"name": "evolvee"},
            "benchmark": {"options": {**OPTIONS, **options}}}


def _job(tmp_path: Path, *, sha: str = ROOT, scores: dict | None = None, rows: dict | None = None,
         options: dict | None = None) -> Path:
    job = tmp_path / "job"
    native = job / "native"
    native.mkdir(parents=True)
    (native / "evolvee_checkout.txt").write_text(f"/e/evolvee.git@x HEAD={sha}\n")
    scores = SCORES if scores is None else scores
    for task, values in scores.items():
        for n, value in enumerate(values):
            d = native / "m" / "tasks" / f"{task}__s{n}"
            d.mkdir(parents=True)
            (d / "result.txt").write_text(f"{value}\n")
    rows = rows if rows is not None else {t: len(v) for t, v in scores.items()}
    (job / "run.json").write_text(json.dumps({"per_task_results": [
        {"task_id": f"{t}__s{i}", "reward": 0.0} for t, n in rows.items() for i in range(n)]}))
    (job / "run.beagle.json").write_text(json.dumps({"config": _config(**(options or {}))}))
    return job


def _check(job, *, protocol=True, **kw):
    args = {"root_sha": ROOT, "tasks": TASKS, "k": K, "hooks": HOOKS}
    args.update(kw)
    return bf.check(job, protocol=bf.protocol_line(_config(), HOOKS) if protocol else None, **args)


def test_a_valid_job_passes_with_mean_lines(tmp_path) -> None:
    lines = _check(_job(tmp_path))
    assert any(line.endswith("infra 0: ok") for line in lines)
    assert "043 mean 0.95 (3/5)" in lines and "069 mean 0.58 (1/5)" in lines
    assert "028 mean 1.00 (5/5)" in lines


@pytest.mark.parametrize("make,kw,reason", [
    (lambda p: _job(p, sha="0" * 40), {}, "is not the root commit"),
    (lambda p: _job(p, options={"thinking": "on"}), {}, "protocol differs"),
    (lambda p: _job(p, options={"max_steps": 100}), {}, "protocol differs"),
    (lambda p: _job(p), {"tasks": ["043", "069", "072"]}, "is not the campaign panel"),
    (lambda p: _job(p, scores={**SCORES, "072": [1.0] * 5}), {}, "is not the campaign panel"),
    (lambda p: _job(p), {"k": 3}, "the campaign k is 3"),
    (lambda p: _job(p, scores={**SCORES, "028": [1.0] * 4}, rows={"043": 5, "069": 5, "028": 5}),
     {}, "028 ran 5 sample(s) but 4 have a score"),
    (lambda p: _job(p, rows={"043": 5, "069": 5, "028": 4}),
     {}, "028 ran 4 sample(s) but 5 have a score"),
])
def test_refusals_name_the_reason(tmp_path, make, kw, reason) -> None:
    with pytest.raises(bf.BaselineFromError) as err:
        _check(make(tmp_path), **kw)
    assert reason in str(err.value)


def test_a_plugin_protocol_ignores_options_outside_its_list(tmp_path) -> None:
    _check(_job(tmp_path, options={"num_envs": 12}))             # not a protocol key of the plugin


def test_an_infra_sample_refuses(tmp_path) -> None:
    job = _job(tmp_path)
    next(job.rglob("069__s1")).joinpath("infra.json").write_text("{}")
    with pytest.raises(bf.BaselineFromError, match="1 infra sample"):
        _check(job)


def test_without_a_plugin_the_generic_readers_apply(tmp_path) -> None:
    """Default hooks: protocol = model, agent and every scalar option; commit = config ref."""
    line = bf.protocol_line(_config())
    assert line == bf.generic_protocol(_config())
    assert line == ("protocol run_model=m-1 harness=evolvee agent=harness.agent:Agent max_steps=200 "
                    "model=m-1 num_envs=8 thinking=off")
    assert bf.protocol_line(_config(num_envs=12)) != line       # every scalar option counts
    job = _job(tmp_path)
    assert bf.job_commit(job) == ""                              # no ref in the config
    assert bf.job_commit(job, HOOKS) == ROOT


def test_the_launcher_refuses_before_anything_starts(tmp_path) -> None:
    job = _job(tmp_path, options={"thinking": "on"})
    cfg = SimpleNamespace(baseline_from=str(job), subset_tasks=TASKS, mini_eval_k_samples=K)
    run_config = _config()
    with pytest.raises(bf.BaselineFromError, match="protocol differs"):
        _launch.check_baseline_from(cfg, run_config, SimpleNamespace(ref=ROOT), log=lambda *a: None,
                                    hooks=HOOKS)
    lines: list[str] = []
    cfg.baseline_from = str(_job(tmp_path / "ok"))
    _launch.check_baseline_from(cfg, run_config, SimpleNamespace(ref=ROOT), log=lines.append, hooks=HOOKS)
    assert "[darwinx] 069 mean 0.58 (1/5)" in lines
    src = (Path(_launch.__file__).parent / "algorithm.py").read_text()
    assert src.index("_launch.check_baseline_from(") < src.index("_launch.run_campaign(")


def test_unset_baseline_from_is_a_no_op_everywhere(tmp_path, monkeypatch) -> None:
    """Default: the launcher check returns before reading anything; the baseline eval runs."""
    called = []
    monkeypatch.setattr(bf, "check", lambda *a, **k: called.append(1))
    cfg = SimpleNamespace(baseline_from=None, config_path=tmp_path / "missing.yaml")
    _launch.check_baseline_from(cfg, _config(), SimpleNamespace(ref="x"), log=called.append)
    assert called == []
    assert pipeline.PipelineConfig.__dataclass_fields__["baseline_from"].default is None


def test_the_hparam_reaches_the_pipeline_config(tmp_path) -> None:
    assert DarwinXConfig(baseline_from="/j").baseline_from == "/j"
    cfg = _launch.build_pipeline_config(
        pipeline.PipelineConfig, campaign="c", reports_root=tmp_path, repo_root=tmp_path,
        config_path=tmp_path / "c.yaml", evolver_model="m", subset_tasks=TASKS,
        hparams={"baseline_from": "/j"},
    )
    assert cfg.baseline_from == "/j"


def _pipe(tmp_path, monkeypatch, job, *, root_sha=ROOT, hooks: EvolveHooks = HOOKS, **cfg):
    store: dict = {}

    def no_eval(*a, **k):
        raise AssertionError("a baseline eval was started")

    monkeypatch.setattr(pipeline.eval_runner, "run_full_avg_k", no_eval)
    monkeypatch.setattr(pipeline.tree, "update_pipeline", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.tree, "heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.tree, "update_node",
                        lambda conn, nid, **kw: store.setdefault("node", kw))
    root = SimpleNamespace(id="rootnode1", parent_id=None, commit_sha=root_sha)
    monkeypatch.setattr(pipeline.tree, "get_node", lambda conn, nid: root)
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.log = logging.getLogger("r30")
    pipe.conn = None
    pipe.pipeline_id = "p30"
    pipe.parent_node = root
    pipe.worktree = None
    pipe._hooks = hooks
    pipe.cfg = tm.cfg(**{
        "baseline_from": str(job), "baseline_logs": None, "subset_tasks": TASKS,
        "subset_label": "subset", "mini_eval_k_samples": K, "adaptive_subset_enabled": False,
        "bootstrap_only": True, "config_path": tmp_path / "c.yaml", "repo_root": tmp_path, **cfg})
    pipe._search_eval = lambda node=None: None
    pipe._run_full = no_eval
    pipe._persist_node_eval_result = lambda **kw: store.setdefault("persisted", kw)
    for name in ("_write_root_works_md", "_populate_passing_pool"):
        setattr(pipe, name, lambda *a, **k: None)
    return pipe, store


def test_the_precursor_scores_the_root_from_the_job_and_runs_nothing(tmp_path, monkeypatch, caplog) -> None:
    job = _job(tmp_path)
    pipe, store = _pipe(tmp_path, monkeypatch, job)
    with caplog.at_level(logging.INFO):
        pipe._phase2_baseline()
    persisted = store["persisted"]
    result = persisted["result"]
    assert persisted["node_id"] == "rootnode1" and persisted["eval_kind"] == "subset_final"
    assert persisted["metadata"] == {"basis": "baseline_from"}
    assert Path(result.job_dir) == job and sorted(result.task_names) == sorted(TASKS)
    assert result.task_rewards["043"] == pytest.approx(0.6)          # pass rate, as a real baseline
    _score, means = pipeline._mean_node_score(result, HOOKS.sample_scores)   # R29 reads the same job
    assert means["069"] == pytest.approx(0.576)
    assert store["node"]["status"] == "completed"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "root rootnode1 scored from baseline_from" in text and "no baseline job started" in text
    assert "043 mean 0.95 (3/5)" in text


def test_the_precursor_refuses_a_job_from_another_commit(tmp_path, monkeypatch) -> None:
    pipe, store = _pipe(tmp_path, monkeypatch, _job(tmp_path), root_sha="1" * 40)
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        pipe._phase2_baseline()
    assert "persisted" not in store


def test_a_non_root_parent_or_adaptive_mode_never_reads_baseline_from(tmp_path, monkeypatch) -> None:
    pipe, _store = _pipe(tmp_path, monkeypatch, _job(tmp_path))
    called = []
    pipe._baseline_from_result = lambda jobs: called.append(jobs)
    pipe.parent_node.parent_id = "grandparent"
    with pytest.raises(AssertionError, match="a baseline eval was started"):
        pipe._phase2_baseline()                      # MAIN's baseline eval path
    assert called == []
