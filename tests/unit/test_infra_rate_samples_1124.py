"""infra_abort_rate and R48(a): with the field set, the baseline INFRA rate counts samples (for a
job without per-sample run.json rows, through ``hooks.sample_scores(samples=True)``) and stops
before propose above the rate. Unset (the default): no abort exists.

Ported from osworld-v2 (tests/unit/test_infra_rate_samples_1124.py); the R48(b) lineage-table
test is already in test_lineage_history_r49_1124 (commit 3)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx import baseline_from as bf
from tests.unit import task_mean_support as tm
from tests.unit import test_baseline_from_1123 as r30
from tests.unit import test_baseline_from_multi_1123 as r43

pipeline = tm.pipeline


def _pipe(rate=0.20):
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.log = logging.getLogger("r48")
    pipe.cfg = tm.cfg(infra_abort_rate=rate)
    pipe._hooks = r30.HOOKS
    pipe.child_node = pipe.parent_node = None
    return pipe


def test_a_two_job_list_counts_samples(tmp_path, caplog) -> None:
    screen = r43._job(tmp_path, "screen", r43.SCREEN)
    canary = r43._job(tmp_path, "c1", r43.CANARY)
    dest = bf.combined_job([str(screen), str(canary)], r43.PANEL, tmp_path / "combined", r30.HOOKS)
    pipe = _pipe()
    result = SimpleNamespace(job_dir=dest, raw={"per_task_results": [{"task_id": t} for t in r43.PANEL]})
    with caplog.at_level(logging.INFO):
        pipe._abort_if_infra_rate(result)
    assert "baseline INFRA rate 0% (0/30 samples)" in caplog.text        # 6 tasks x 5, not 0/6


def test_infra_samples_count_against_the_abort_rule(tmp_path) -> None:
    job = r30._job(tmp_path, scores={"043": [1.0] * 5, "069": [0.5] * 5})
    (job / "run.json").unlink()                                          # no per-sample rows
    for n in range(3):
        next(job.rglob(f"069__s{n}")).joinpath("infra.json").write_text("{}")
    pipe = _pipe()
    with pytest.raises(RuntimeError, match="INFRA rate 30%"):
        pipe._abort_if_infra_rate(SimpleNamespace(job_dir=job, raw={}))
    _pipe(rate=0.5)._abort_if_infra_rate(SimpleNamespace(job_dir=job, raw={}))    # 30% <= 50%


def test_run_json_rows_are_used_when_present(tmp_path, caplog) -> None:
    job = r30._job(tmp_path, scores={"043": [1.0] * 5})
    with caplog.at_level(logging.INFO):
        _pipe()._abort_if_infra_rate(SimpleNamespace(job_dir=job, raw={}))
    assert "baseline INFRA rate 0% (0/5 samples)" in caplog.text


@pytest.mark.parametrize("rate,calls", [(None, 0), (0.2, 1)])
def test_the_baseline_aborts_only_when_the_rate_is_set(tmp_path, monkeypatch, rate, calls) -> None:
    pipe, _store = r30._pipe(tmp_path, monkeypatch, r30._job(tmp_path), infra_abort_rate=rate)
    seen = []
    pipe._abort_if_infra_rate = lambda result: seen.append(result)
    pipe._phase2_baseline()
    assert len(seen) == calls
    assert pipeline.PipelineConfig.__dataclass_fields__["infra_abort_rate"].default is None
