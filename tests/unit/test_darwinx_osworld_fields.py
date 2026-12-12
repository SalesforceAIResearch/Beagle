"""The OSWorld-V2 integration fields: config surface only.

Each field is declared on DarwinXConfig and on the driver's PipelineConfig under the same name, so a
value set in the run config reaches the pipeline as an hparam (no env var). Every default
reproduces the behaviour before the field existed; the flags that only act through another one are
rejected at load time without it. Nothing in the pipeline reads these fields yet: the golden replay
(test_golden_default_behaviour.py) runs with all of them at their declared defaults.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from pydantic import ValidationError

from beagle.algorithms.darwinx import _launch
from beagle.algorithms.darwinx.algorithm import DarwinX
from beagle.algorithms.darwinx.config import DarwinXConfig

# field -> (a non-default value, the other fields it needs to be valid)
TASK_MEAN = {"gate_basis": "task_mean"}
FIELDS: dict[str, tuple[object, dict]] = {
    "gate_basis": ("task_mean", {}),
    "final_keep_rule": ("claimed", TASK_MEAN),
    "gate_tolerance": ("parent_sd", TASK_MEAN),
    "canary_escalate_k": (3, TASK_MEAN),
    "escalate_claimed": (True, {**TASK_MEAN, "canary_escalate_k": 3}),
    "rerun_allzero_parent_min": (0.8, TASK_MEAN),
    "claim_active_failing_only": (True, {}),
    "task_id_match": ("token", {}),
    "step_error_tolerance": (3, {}),
    "infra_abort_rate": (0.2, {}),
    "guard_canary_count": (2, {}),
    "guard_canary_tasks": (["073", "028"], {}),
    "lineage_heldout_tasks": (["024", "056"], {}),
    "lineage_heldout_source": ("run log 2026-11-24", {}),
    "lineage_heldout_pending": (["074"], {}),
    "lineage_heldout_append": (["081"], {}),
    "lineage_root_commit": ("a" * 40, {}),
    "lineage_results_root": (str(Path(__file__).parent), {}),     # must be an existing directory
    "baseline_from": (["/fx/job-a", "/fx/job-b"], {}),
    "lineage_history": (True, {}),
    "near_miss_repair": (True, {"lineage_history": True}),
    "self_contrast_traces": (True, {}),
    "failing_claimed_traces": (True, {}),
    "teacher_corpus": ("/fx/harvest.tsv", {}),
    "teacher_sources": ("all", {}),
    "teacher_exclude": (["/fx/campaign-x"], {}),
    "prompt_dir": ("/fx/prompts", {}),
    "proposer_sandbox": (True, {}),
    "sandbox_hide_paths": (["/fx/benchmark-tree"], {}),
    "sandbox_strip_globs": (["**/eval.log"], {}),
    "skill_rate": (0.6, {**TASK_MEAN, "prompt_dir": "/fx/prompts"}),
    "env_rate": (0.1, {**TASK_MEAN, "prompt_dir": "/fx/prompts"}),
    "env_target": ("env/patches", {}),
    "env_target_doc": ("guest setup patches", {}),
    "code_theme": ("retries", {}),
    "code_trace": ("/fx/trace.json", {}),
}


def _pipeline_config_cls():
    _launch.prepare_import_path()
    from evolve.pipeline import PipelineConfig
    return PipelineConfig


def _pipeline_config(hparams: dict, tmp_path):
    return _launch.build_pipeline_config(
        _pipeline_config_cls(), campaign="fx", reports_root=tmp_path, repo_root=tmp_path,
        config_path=tmp_path / "fx.yaml", evolver_model="m", subset_tasks=None, hparams=hparams)


def test_every_field_is_declared_on_both_configs() -> None:
    pc_fields = {f.name for f in dataclasses.fields(_pipeline_config_cls())}
    assert set(FIELDS) <= set(DarwinXConfig.model_fields)
    assert set(FIELDS) <= pc_fields


@pytest.mark.parametrize("name", sorted(FIELDS))
def test_a_set_field_reaches_pipeline_config(name, tmp_path) -> None:
    value, needs = FIELDS[name]
    algo = DarwinX(**{**needs, name: value})
    assert algo.hparams[name] == value
    pc = _pipeline_config(dict(algo.hparams), tmp_path)
    assert getattr(pc, name) == value
    for dep, dep_value in needs.items():
        assert getattr(pc, dep) == dep_value


def test_unset_fields_add_no_hparams_and_the_driver_default_applies(tmp_path) -> None:
    algo = DarwinX()
    assert not set(FIELDS) & set(algo.hparams)
    cfg = DarwinXConfig()
    assert all(getattr(cfg, name) is None for name in FIELDS)   # None = unset
    pc = _pipeline_config(dict(algo.hparams), tmp_path)
    declared = {f.name: (f.default if f.default is not dataclasses.MISSING else f.default_factory())
                for f in dataclasses.fields(_pipeline_config_cls()) if f.name in FIELDS}
    for name in FIELDS:
        assert getattr(pc, name) == declared[name], name
    # PipelineConfig's defaults are the ones that reproduce MAIN.
    assert (pc.gate_basis, pc.final_keep_rule, pc.gate_tolerance) == ("legacy", "score", "fixed")
    assert (pc.self_contrast_traces, pc.lineage_history, pc.proposer_sandbox) == (False,) * 3
    assert pc.infra_abort_rate is None and pc.step_error_tolerance == 0
    assert pc.guard_canary_count == 1 and pc.guard_canary_tasks == []
    assert pc.lineage_heldout_source == "config" and pc.teacher_sources == "self"
    assert pc.task_id_match == "substring"


def test_setting_a_field_to_the_driver_default_is_still_unset_for_the_validator() -> None:
    DarwinXConfig(gate_basis="legacy", final_keep_rule="score", gate_tolerance="fixed",
                  escalate_claimed=False, near_miss_repair=False, lineage_history=False)


def test_no_field_becomes_an_env_var() -> None:
    base = DarwinXConfig().to_driver_env()
    every = {}
    for name, (value, needs) in FIELDS.items():
        every.update(needs)
        every[name] = value
    # proposer_sandbox is refused together with a lane rate (skill nodes only): check it alone.
    sandbox = every.pop("proposer_sandbox")
    assert DarwinXConfig(**every).to_driver_env() == base
    assert DarwinXConfig(proposer_sandbox=sandbox).to_driver_env() == base


@pytest.mark.parametrize("kwargs,match", [
    ({"final_keep_rule": "claimed"}, "final_keep_rule='claimed' requires gate_basis='task_mean'"),
    ({"canary_escalate_k": 3}, "canary_escalate_k requires gate_basis='task_mean'"),
    ({"escalate_claimed": True, "canary_escalate_k": 3},
     "canary_escalate_k requires gate_basis='task_mean'"),
    ({"rerun_allzero_parent_min": 0.8}, "rerun_allzero_parent_min requires gate_basis='task_mean'"),
    ({"gate_tolerance": "parent_sd"}, "gate_tolerance='parent_sd' requires gate_basis='task_mean'"),
    ({"gate_basis": "task_mean", "escalate_claimed": True}, "escalate_claimed requires canary_escalate_k"),
    ({"near_miss_repair": True}, "near_miss_repair requires lineage_history"),
])
def test_dependent_flags_are_rejected_alone(kwargs, match) -> None:
    with pytest.raises(ValidationError, match=match):
        DarwinXConfig(**kwargs)


def test_the_full_osworld_combination_is_valid() -> None:
    DarwinXConfig(gate_basis="task_mean", final_keep_rule="claimed", gate_tolerance="parent_sd",
                  canary_escalate_k=3,
                  escalate_claimed=True, rerun_allzero_parent_min=0.8, lineage_history=True,
                  near_miss_repair=True)


def test_unknown_values_are_rejected() -> None:
    for kwargs in ({"gate_basis": "mean"}, {"final_keep_rule": "sum"},
                   {"gate_tolerance": "sd"}, {"teacher_sources": "others"},
                   {"task_id_match": "regex"}):
        with pytest.raises(ValidationError):
            DarwinXConfig(**kwargs)
