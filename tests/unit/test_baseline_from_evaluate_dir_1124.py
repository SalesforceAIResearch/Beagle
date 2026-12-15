"""R46.1: baseline_from accepts a `beagle evaluate` run dir (run.json summary, no run.beagle.json).

Ported from osworld-v2 (tests/unit/test_baseline_from_evaluate_dir_1124.py), minus the check
against a stored campaign run on the host."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from beagle.algorithms.darwinx import baseline_from as bf
from tests.unit import test_baseline_from_1123 as r30

ROOT = r30.ROOT
HOOKS = r30.HOOKS


def _evaluate_dir(tmp_path: Path, scores: dict, *, checkout: bool = True, ref: str = ROOT) -> Path:
    run = tmp_path / "heldout_x"
    job = r30._job(tmp_path, scores=scores)          # tmp_path/job with native/, run.json, run.beagle.json
    (job / "run.beagle.json").unlink()
    cfg = r30._config()
    cfg["agent"]["source"] = {"repo": "/e/evolvee.git", "ref": ref}
    (job / "run.json").write_text(json.dumps({"run_id": "x", "config": cfg, "totals": {}}))
    if not checkout:
        (job / "native" / "evolvee_checkout.txt").unlink()
    job.rename(run)
    return run


def _check(jobs, tasks):
    return bf.check(jobs, root_sha=ROOT, tasks=tasks, k=5, protocol=bf.protocol_line(r30._config(), HOOKS),
                    hooks=HOOKS)


def test_an_evaluate_run_dir_passes_the_r30_r43_checks(tmp_path) -> None:
    run = _evaluate_dir(tmp_path, {"045": [1.0] * 5, "068": [0.8] * 5, "024": [0.0] * 5})
    lines = _check([str(run)], ["045", "068"])
    assert f"baseline_from {run} -> ['045', '068']" in lines
    assert any("ignoring tasks not in the panel: ['024']" in line for line in lines)


def test_commit_comes_from_the_config_without_a_plugin_commit(tmp_path) -> None:
    run = _evaluate_dir(tmp_path, {"045": [1.0] * 5}, checkout=False)
    assert bf.job_commit(run, HOOKS) == ROOT
    _check([str(run)], ["045"])
    other = _evaluate_dir(tmp_path / "o", {"045": [1.0] * 5}, checkout=False, ref="1" * 40)
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        _check([str(other)], ["045"])


def test_a_summary_run_json_does_not_count_as_missing_samples(tmp_path) -> None:
    run = _evaluate_dir(tmp_path, {"045": [1.0] * 5})
    assert bf._run_rows(run) is None


def test_the_combined_dir_carries_its_protocol(tmp_path) -> None:
    run = _evaluate_dir(tmp_path, {"045": [1.0] * 5})
    dest = bf.combined_job([str(run)], ["045"], tmp_path / "combined", HOOKS)
    assert bf.job_protocol_line(dest, HOOKS) == bf.protocol_line(r30._config(), HOOKS)
