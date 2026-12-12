"""R10 (ported): the claimed tasks' skill areas (``hooks.related_apps``) reach the prompt, and an
implement stage that leaves a claimed task with no ``<skill root>/<area>/SKILL.md`` is sent back
once. Default hooks name no area: no block, no check. Rewritten against fake hooks (osworld-v2
read OSWorld task files and its own prompt set)."""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as tm

APPS = {"001": ["chrome"], "043": ["chrome", "calendar"], "072": []}
ARGS = {"claimed": {"001": [1.0] * 3, "043": [1.0] * 3}, "canaries": {"C": [1.0] * 3},
        "parent": {"001": [0.0] * 3, "043": [0.0] * 3, "C": [1.0] * 3}}


class Hooks(tm.FakeHooks):
    def related_apps(self, task_id):
        return list(APPS.get(task_id, []))


def test_the_context_lists_each_claimed_tasks_areas(tmp_path) -> None:
    p = tm.lineage_pipe(tmp_path, claimed=("001", "043", "072"))
    p._hooks = Hooks()
    ctx = p._with_evidence_context({})
    assert ctx["claimed_apps_block"] == (
        "Related skill areas of the claimed tasks (each claimed task needs a `memory/<area>/SKILL.md` "
        "for at least one of its areas):\n- 001: chrome\n- 043: chrome, calendar")
    assert ctx["allowed_skill_dirs"] == ["chrome", "calendar"]


@pytest.mark.parametrize("builder", ["analyze", "implement"])
def test_both_prompts_show_the_areas_once(tmp_path, builder) -> None:
    def setup(q):
        q.claimed_tasks = ["001"]

    text = tm.render(builder, tmp_path, hooks=Hooks(), setup=setup)
    assert text.count("- 001: chrome") == 1
    assert tm.render(builder, tmp_path / "d", setup=setup).count("Related skill areas") == 0


def test_the_gap_is_the_tasks_with_no_skill_file(tmp_path) -> None:
    repo, _sha = tm.skill_repo(tmp_path)                        # memory/chrome/SKILL.md only
    p = tm.lineage_pipe(repo, claimed=("001", "043", "072"))
    p._hooks = Hooks()
    assert p._skill_coverage_gap() == []
    p.claimed_tasks = ["043", "999"]
    APPS["999"] = ["calc"]
    try:
        assert p._skill_coverage_gap() == [("999", ["calc"])]
        assert p._format_missing_skills(p._skill_coverage_gap()).endswith("Missing:\n- 999: calc")
    finally:
        del APPS["999"]


def test_implement_is_sent_back_once(tmp_path, monkeypatch) -> None:
    notes = []
    real = tm.pipeline.SelfEvolvePipeline._format_missing_skills

    def note(self, gap):
        notes.append(gap)
        return real(self, gap)

    monkeypatch.setattr(tm.pipeline.SelfEvolvePipeline, "_format_missing_skills", note)
    _out, p, _rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=Hooks(), **ARGS)
    assert notes == [[("001", ["chrome"]), ("043", ["chrome", "calendar"])]]   # /fx worktree: no skills
    assert p._skill_implement_sent_back is True


def test_default_hooks_check_nothing(tmp_path, monkeypatch) -> None:
    _out, p, _rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", **ARGS)
    assert "_skill_implement_sent_back" not in p.__dict__
    q = tm.lineage_pipe(tmp_path, claimed=("001",))
    assert q._skill_coverage_gap() == [] and q._with_evidence_context({})["claimed_apps_block"] == ""
