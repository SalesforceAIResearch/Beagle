"""R42 (gate_tolerance: parent_sd, under gate_basis: task_mean): per-task claimed tolerance from the
parent's own samples. Canaries are not touched: their floor stays the fixed regression margin."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx.vendor.evolve import gate_units as gu
from tests.unit import task_mean_support as s

A = 0.12 / (4 / 5) ** 0.5
PARENT_069 = [0.585 + A, 0.585 - A, 0.585 + A, 0.585 - A, 0.585]
CHILD_069 = [0.525] * 5


def test_population_sd_and_the_clamp() -> None:
    assert gu.sd_population(PARENT_069) == pytest.approx(0.12)
    assert gu.sd_population([1.0, 0.0]) == pytest.approx(0.5)
    assert gu.claim_tolerance(PARENT_069, "parent_sd") == pytest.approx(0.12)
    assert gu.claim_tolerance([0.60, 0.62, 0.58, 0.61, 0.59], "parent_sd") == 0.05
    assert gu.claim_tolerance([1.0, 0.0, 1.0, 0.0, 0.5], "parent_sd") == 0.15
    assert gu.claim_tolerance(PARENT_069, "fixed") == 0.05
    assert gu.claim_tolerance([], "parent_sd") == 0.05


def test_verdict_with_and_without_per_task_tol() -> None:
    child, parent = {"069": 0.525}, {"069": 0.585}
    assert gu.claimed_verdict(child, parent)[0] == "down"
    assert gu.claimed_verdict(child, parent, {"069": 0.12})[0] == "no_change"


def _mini(tmp_path, monkeypatch, mode: str):
    monkeypatch.delenv("DARWINX_GATE_REASONED_VERDICT", raising=False)
    pipe = s.pipe(["069"], parent_job=s.job(tmp_path / "pj", {"069": PARENT_069}), gate_tolerance=mode)
    return pipe._skill_gate_accepts(s.outcome({"069": CHILD_069})), pipe._skill_gate_detail


def test_mini_eval_069_is_not_down_with_parent_sd(tmp_path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO):
        ok, detail = _mini(tmp_path / "sd", monkeypatch, "parent_sd")
    assert (ok, detail) == (False, "no_change")
    assert "tol=0.120" in caplog.text
    assert _mini(tmp_path / "fixed", monkeypatch, "fixed") == (False, "down")


def _final(tmp_path, mode: str, *, monkeypatch):
    from tests.unit import test_claimed_passes_true_k_1123 as r18
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "5")
    monkeypatch.delenv("DARWINX_EVAL_FULLSET_TASKS", raising=False)
    child_job = s.job(tmp_path / "final", {"069": CHILD_069, "043": [0.99] * 5, "C1": [1.0] * 5})
    parent_job = s.job(tmp_path / "pj", {"069": PARENT_069, "043": [0.95] * 5, "C1": [1.0] * 5})
    final = r18._result_k5({"069": 0.0, "043": 0.0, "C1": 1.0}, child_job)
    parent = SimpleNamespace(task_rewards={"069": 0.0, "043": 0.0, "C1": 1.0}, subset_label="full@avg5",
                             metadata_json="{}", job_log_path=str(parent_job))
    pipe = s.pipe(["043", "069"], gate_tolerance=mode)
    improved = pipe._claimed_passes_improved(final=final, parent_eval=parent, parent_solved=["C1"])
    deltas = pipe._claimed_task_deltas(final=final, parent_eval=parent, parent_solved=["C1"])
    return improved, deltas


def test_finalize_uses_the_same_tolerance(tmp_path, monkeypatch) -> None:
    improved, (up, down) = _final(tmp_path / "sd", "parent_sd", monkeypatch=monkeypatch)
    assert improved is True and up == ["043"] and down == []
    improved, (up, down) = _final(tmp_path / "fixed", "fixed", monkeypatch=monkeypatch)
    assert improved is False and down == ["069"]


def test_mini_eval_and_finalize_share_claim_tolerance() -> None:
    src = Path(gu.__file__).with_name("pipeline.py").read_text()
    assert "tol[task] = claim_tolerance(parent_scores, mode)" in src
    assert "return {t: claim_tolerance(scores.get(t) or [], mode) for t in tasks}" in src


def test_canaries_keep_the_fixed_floor_in_parent_sd_mode(tmp_path, monkeypatch) -> None:
    # C1 parent 1.0 x5 (sd 0) vs child 0.7: trips at 1.0 - 0.20 exactly as in fixed mode.
    monkeypatch.setenv("DARWINX_GATE_REGRESSION_MARGIN", "0.20")
    out, _p, rec = s.run_iteration(tmp_path, monkeypatch, claimed={"075": [0.5] * 5},
                                   canaries={"C1": [0.7] * 5}, parent={"075": [0.5] * 5, "C1": [1.0] * 5},
                                   gate_tolerance="parent_sd")
    assert out.failed_canary_tasks == ["C1"] and rec["calls"] == []    # no canary_escalate_k
    assert not hasattr(gu, "canary_margin")


def test_config_field_default_fixed_and_reaches_the_pipeline(tmp_path) -> None:
    from beagle.algorithms.darwinx._launch import build_pipeline_config
    from beagle.algorithms.darwinx.config import DarwinXConfig
    assert DarwinXConfig().gate_tolerance is None                     # unset: PipelineConfig decides
    assert s.pipeline.PipelineConfig.__dataclass_fields__["gate_tolerance"].default == "fixed"
    with pytest.raises(ValueError):
        DarwinXConfig(gate_tolerance="sd")
    cfg = build_pipeline_config(s.pipeline.PipelineConfig, campaign="c", reports_root=tmp_path,
                                repo_root=tmp_path, config_path=tmp_path / "c.yaml", evolver_model="m",
                                subset_tasks=["069"],
                                hparams={"gate_tolerance": "parent_sd", "gate_basis": "task_mean"})
    assert cfg.gate_tolerance == "parent_sd" and cfg.gate_basis == "task_mean"
