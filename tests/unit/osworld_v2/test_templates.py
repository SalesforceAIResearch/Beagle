"""examples/osworld_v2/{evaluate,evolve_skill_lane,evolve_env_lane}.yaml load through the same seams
`beagle evaluate` / `beagle evolve` use, validate as DarwinX configs, and carry the OSWorld-V2 hparams."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import beagle as bgl
from beagle.algorithms.darwinx.config import DarwinXConfig
from beagle.cli._canonical import build_evaluation, build_evolution

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "examples" / "osworld_v2"
EVOLVE = ["evolve_skill_lane.yaml", "evolve_env_lane.yaml"]
ALL = ["evaluate.yaml", *EVOLVE]

SPEC = {"gate_basis": "task_mean", "final_keep_rule": "claimed", "canary_escalate_k": 3,
        "escalate_claimed": True, "rerun_allzero_parent_min": 0.8, "claim_active_failing_only": True,
        "near_miss_repair": True, "step_error_tolerance": 3, "lineage_history": True,
        "self_contrast_traces": True, "failing_claimed_traces": True, "infra_abort_rate": 0.2,
        "task_id_match": "token", "prompt_dir": "beagle/benchmarks/osworld_v2/prompts"}


def _raw(name: str) -> dict:
    return yaml.safe_load((TEMPLATES / name).read_text(encoding="utf-8"))


def test_the_three_templates_exist() -> None:
    assert sorted(p.name for p in TEMPLATES.glob("*.yaml")) == sorted(ALL)


def test_evaluate_loads_through_the_evaluate_seam() -> None:
    raw = _raw("evaluate.yaml")
    cfg, _run_dir = build_evaluation(raw)
    assert cfg.benchmark.name == "osworld-v2" and cfg.runtime.kind == "benchmark-managed"
    assert raw["agent"]["harness"]["name"] in bgl.agents.available()
    assert "<your-org>" in raw["agent"]["harness"]["source"]["repo"]
    assert "algorithm" not in raw and "evolver" not in raw


@pytest.mark.parametrize("name", EVOLVE)
def test_evolve_templates_load_and_validate(name) -> None:
    raw = _raw(name)
    cfg, _run_dir, _run_name = build_evolution(raw)
    assert cfg.benchmark.name == "osworld-v2" and cfg.evolver.name == "claude-code"
    assert raw["evolvee"]["harness"]["name"] in bgl.agents.available()
    assert raw["data"][0]["benchmark"] in bgl.benchmarks.available()
    assert "<your-org>" in raw["evolvee"]["harness"]["source"]["repo"]
    hp = dict(raw["algorithm"]["hparams"])
    DarwinXConfig(**hp)                                   # the typed validator accepts every field
    for key, want in SPEC.items():
        assert hp[key] == want, key


def test_sandbox_is_on_for_skill_nodes_and_off_for_the_env_lane() -> None:
    skill, env = (_raw(n)["algorithm"]["hparams"] for n in EVOLVE)
    assert skill["proposer_sandbox"] is True and "env_rate" not in skill and "skill_rate" not in skill
    assert env["proposer_sandbox"] is False and env["env_rate"] == 1.0
    with pytest.raises(ValueError, match="proposer_sandbox supports skill nodes only"):
        DarwinXConfig(**{**env, "proposer_sandbox": True})
    assert _raw("evolve_env_lane.yaml")["data"][0]["options"]["env_gate_python"]


def test_prompt_dir_holds_the_plugin_prompts() -> None:
    prompts = ROOT / SPEC["prompt_dir"]
    assert sorted(p.name for p in prompts.glob("*.md")) == [
        "analyze.md", "code_implement.md", "env_implement.md", "implement.md"]


@pytest.mark.parametrize("name", EVOLVE)
def test_lineage_results_root_is_only_a_comment(name) -> None:
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    assert "# lineage_results_root:" in text
    assert "lineage_results_root" not in _raw(name)["algorithm"]["hparams"]


@pytest.mark.parametrize("name", ALL)
def test_no_host_specifics(name) -> None:
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    for host in ("/home/", "OSWorld-V2-v21", "OSWorld-V2/", "osworld-memory", "ami-", "nt" + "fy", "RELAY"):
        assert host not in text, host
    assert "client_password_env:" in text and "client_password:" not in text
