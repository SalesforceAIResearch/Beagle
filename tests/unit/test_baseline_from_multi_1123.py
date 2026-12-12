"""R43.2: baseline_from as a list of jobs; each panel task from exactly one of them.

Ported from osworld-v2 (tests/unit/test_baseline_from_multi_1123.py), against the fake hooks;
the campaign-config launcher line (campaign_rules) is not part of core."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from beagle.algorithms.darwinx import baseline_from as bf
from beagle.algorithms.darwinx.config import DarwinXConfig
from tests.unit import test_baseline_from_1123 as r30

ROOT = r30.ROOT
K = 5
HOOKS = r30.HOOKS
PANEL = ["043", "069", "072", "075", "028", "030"]
SCREEN = {"043": [1.0, 1.0, 1.0, 0.875, 0.875], "069": [0.5] * 5, "072": [0.9] * 5,
          "075": [0.8] * 5, "013": [0.0] * 5}               # 013: screened, not in this panel
CANARY = {"028": [1.0] * 5, "030": [1.0] * 5}


def _job(tmp_path: Path, name: str, scores: dict) -> Path:
    return r30._job(tmp_path / name, scores=scores)


def _check(jobs, tasks=PANEL):
    return bf.check([str(j) for j in jobs], root_sha=ROOT, tasks=tasks, k=K,
                    protocol=bf.protocol_line(r30._config(), HOOKS), hooks=HOOKS)


def test_two_jobs_cover_four_claimed_and_two_canaries(tmp_path) -> None:
    screen, canary = _job(tmp_path, "screen", SCREEN), _job(tmp_path, "c1", CANARY)
    lines = _check([screen, canary])
    assert f"baseline_from {screen} -> ['043', '069', '072', '075']" in lines
    assert f"baseline_from {canary} -> ['028', '030']" in lines
    assert "baseline_from job: ignoring tasks not in the panel: ['013']" in lines   # superset
    assert "043 mean 0.95 (3/5)" in lines and "028 mean 1.00 (5/5)" in lines


def test_a_missing_task_is_refused(tmp_path) -> None:
    screen = _job(tmp_path, "screen", SCREEN)
    with pytest.raises(bf.BaselineFromError, match=r"no listed job has \['028', '030'\]"):
        _check([screen])


def test_a_task_in_two_jobs_is_refused(tmp_path) -> None:
    screen = _job(tmp_path, "screen", SCREEN)
    both = _job(tmp_path, "both", {**CANARY, "072": [0.5] * 5})
    with pytest.raises(bf.BaselineFromError, match="072 is in two listed jobs"):
        _check([screen, both])


def test_infra_counts_only_for_panel_tasks(tmp_path) -> None:
    screen, canary = _job(tmp_path, "screen", SCREEN), _job(tmp_path, "c1", CANARY)
    next(screen.rglob("013__s2")).joinpath("infra.json").write_text("{}")      # ignored task
    _check([screen, canary])
    next(screen.rglob("069__s1")).joinpath("infra.json").write_text("{}")      # panel task
    with pytest.raises(bf.BaselineFromError, match="069 has 1 infra sample"):
        _check([screen, canary])


def test_every_job_must_be_at_the_root_and_on_the_protocol(tmp_path) -> None:
    screen = _job(tmp_path, "screen", SCREEN)
    other = r30._job(tmp_path / "c1", sha="1" * 40, scores=CANARY)
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        _check([screen, other])
    off = r30._job(tmp_path / "c2", scores=CANARY, options={"thinking": "on"})
    with pytest.raises(bf.BaselineFromError, match="protocol differs"):
        _check([screen, off])


def test_a_single_job_keeps_the_r30_rule(tmp_path) -> None:
    screen = _job(tmp_path, "screen", SCREEN)
    with pytest.raises(bf.BaselineFromError, match="is not the campaign panel"):
        bf.check(str(screen), root_sha=ROOT, tasks=["043", "069", "072", "075"], k=K, hooks=HOOKS)


def test_the_precursor_scores_the_root_from_a_combined_job(tmp_path, monkeypatch, caplog) -> None:
    screen, canary = _job(tmp_path, "screen", SCREEN), _job(tmp_path, "c1", CANARY)
    pipe, store = r30._pipe(tmp_path, monkeypatch, screen,
                            baseline_from=[str(screen), str(canary)], subset_tasks=PANEL)
    pipe.campaign_dir = tmp_path / "campaign"
    with caplog.at_level(logging.INFO):
        pipe._phase2_baseline()                      # run_full_avg_k raises if called
    result = store["persisted"]["result"]
    combined = Path(result.job_dir)
    assert combined == tmp_path / "campaign" / "baseline_from_job"
    sources = json.loads((combined / "sources.json").read_text())
    assert sources["028"].endswith("c1/job") and sources["072"].endswith("screen/job")
    assert sorted(HOOKS.sample_scores(combined)) == sorted(PANEL)              # 013 left out
    means = {"043": 0.95, "069": 0.5, "072": 0.9, "075": 0.8, "028": 1.0, "030": 1.0}
    assert store["node"]["score"] == pytest.approx(sum(means.values()) / 6)
    assert "no baseline job started" in caplog.text


def test_the_combined_job_keeps_each_sample_at_its_path_for_the_default_reader(tmp_path) -> None:
    """Default hooks (harbor trial ``result.json``): the combined dir is read the same way."""
    def trial_job(name, scores):
        job = tmp_path / name
        for task, values in scores.items():
            for n, v in enumerate(values):
                d = job / f"{task}__t{n}"
                (d / "verifier").mkdir(parents=True)
                (d / "result.json").write_text(json.dumps(
                    {"task_name": task, "verifier_result": {"rewards": {"reward": v}}}))
        return job
    a, b = trial_job("a", {"x": [1.0, 0.0]}), trial_job("b", {"y": [1.0, 1.0], "x": [0.5, 0.5]})
    dest = bf.combined_job([str(a), str(b)], ["x", "y"], tmp_path / "combined")
    assert bf.scores_from_job(dest) == {"x": [1.0, 0.0], "y": [1.0, 1.0]}


def test_config_accepts_a_list() -> None:
    assert DarwinXConfig(baseline_from=["/a", "/b"]).baseline_from == ["/a", "/b"]
