"""R67 (ported, core part): ``prompt_dir`` overlays the prompt templates; unset, the lookup is MAIN's.

A template in ``prompt_dir`` wins over ``DARWINX_GATE_PROMPT_DIR`` and the built-in set; any other
template falls through to that lookup unchanged. An overlay template may use every slot the
pipeline passes, with all flags off. The pin resolution and the dry-run template check of
osworld-v2 (``_launch.resolve_pinned_path``, ``campaign_rules``) are launcher code, not ported.
"""
from __future__ import annotations

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
BUILTIN = pipeline._prompt_path("analyze.md").parent


def test_unset_resolves_as_main(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DARWINX_GATE_PROMPT_DIR", raising=False)
    assert pipeline._prompt_path("analyze.md") == BUILTIN / "analyze.md"
    assert pipeline._prompt_path("analyze.md", overlay=None) == BUILTIN / "analyze.md"
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "analyze.md").write_text("legacy\n")
    monkeypatch.setenv("DARWINX_GATE_PROMPT_DIR", f"{tmp_path / 'missing'}:{legacy}")
    assert pipeline._prompt_path("analyze.md", overlay=None) == legacy / "analyze.md"
    assert pipeline._prompt_path("implement.md", overlay=None) == BUILTIN / "implement.md"


def test_the_overlay_wins_and_falls_through_per_file(tmp_path, monkeypatch) -> None:
    legacy, overlay = tmp_path / "legacy", tmp_path / "overlay"
    for d in (legacy, overlay):
        d.mkdir()
        (d / "analyze.md").write_text(f"{d.name}\n")
    (legacy / "implement.md").write_text("legacy\n")
    monkeypatch.setenv("DARWINX_GATE_PROMPT_DIR", str(legacy))
    assert pipeline._prompt_path("analyze.md", overlay=str(overlay)) == overlay / "analyze.md"
    assert pipeline._prompt_path("implement.md", overlay=str(overlay)) == legacy / "implement.md"
    assert pipeline._prompt_path("review.md", overlay=str(overlay)) == BUILTIN / "review.md"


def test_the_pipeline_reads_its_prompt_dir_field(tmp_path) -> None:
    (tmp_path / "analyze.md").write_text("x\n")
    p = tm.lineage_pipe(None)
    assert p._template_path("analyze.md") == BUILTIN / "analyze.md"
    p.cfg.prompt_dir = str(tmp_path)
    assert p._template_path("analyze.md") == tmp_path / "analyze.md"


def test_an_overlay_may_use_every_slot_with_all_flags_off(tmp_path) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    slots = ("lint_rules_block", "claimed_apps_block", "allowed_skill_dirs", "lineage_history_block",
             "repair_block")
    (prompts / "analyze.md").write_text("A " + " ".join("[{{ " + s + " }}]" for s in slots) + "\n")
    (prompts / "implement.md").write_text("I {{ plan_text }} {{ lint_rules_block }}|\n")
    assert tm.render("analyze", tmp_path / "a", prompt_dir=str(prompts)) == "A [] [] [[]] [] []\n"
    assert tm.render("implement", tmp_path / "i", prompt_dir=str(prompts)).startswith("I ## Plan")


def test_the_hparam_reaches_the_pipeline_config(tmp_path) -> None:
    from beagle.algorithms.darwinx._launch import build_pipeline_config
    cfg = build_pipeline_config(
        pipeline.PipelineConfig, campaign="c", reports_root=tmp_path, repo_root=tmp_path,
        config_path=tmp_path / "c.yaml", evolver_model="m", subset_tasks=["072"],
        hparams={"prompt_dir": str(tmp_path / "prompts")})
    assert cfg.prompt_dir == str(tmp_path / "prompts")
    assert pipeline.PipelineConfig.__dataclass_fields__["prompt_dir"].default is None
