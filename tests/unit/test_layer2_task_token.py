"""Layer 2 must not read a screen height as a task id (task_id_match="token").

Ported from osworld-v2 (tests/unit/test_layer2_task_token.py). The whole-token match runs only with
``task_id_match="token"``; the default ``"substring"`` keeps the existing match, so ``080`` inside
``1080`` is still flagged. The osworld-v2 ``review_timed_out`` case is not part of this change.
"""

from __future__ import annotations

from beagle.algorithms.darwinx.vendor.evolve import generalization as gen
from tests.unit import task_mean_support as tm

pipeline = tm.pipeline


def _diff(line: str) -> str:
    return (
        "--- a/harness/test_terminate.py\n"
        "+++ b/harness/test_terminate.py\n"
        "@@ -1 +1 @@\n"
        f"+{line}\n"
    )


SCREEN = "prompt_agent = agent.OpenGCUAAgent(max_steps=2, screen_size=(1920, 1080))"


def test_screen_size_1080_is_not_task_080() -> None:
    violations = gen.scan_diff(_diff(SCREEN), claimed_tasks=["080"], task_id_match="token")
    assert violations == []


def test_task_id_matches_as_its_own_token() -> None:
    for line in ("080", "task_080", '"080"', "_080"):
        violations = gen.scan_diff(_diff(line), claimed_tasks=["080"], task_id_match="token")
        assert [item.kind for item in violations] == ["task_name"], line
        assert violations[0].pattern == "080"


def test_the_default_keeps_the_substring_match() -> None:
    for kw in ({}, {"task_id_match": "substring"}):
        violations = gen.scan_diff(_diff(SCREEN), claimed_tasks=["080"], **kw)
        assert [item.kind for item in violations] == ["task_name"], kw
        assert violations[0].pattern == "080"


def test_pipeline_config_defaults_to_substring() -> None:
    assert pipeline.PipelineConfig.__dataclass_fields__["task_id_match"].default == "substring"


ARGS = {"claimed": {"080": [1.0] * 3}, "canaries": {"C": [1.0] * 3},
        "parent": {"080": [0.0] * 3, "C": [1.0] * 3}}


def _task_name_hits(out) -> list:
    return [v for v in out.guard_violations if getattr(v, "kind", None) == "task_name"]


def test_the_pipeline_passes_task_id_match_to_layer2(tmp_path, monkeypatch) -> None:
    out, _p, _rec = tm.run_iteration(tmp_path / "token", monkeypatch, gate_basis="legacy",
                                     task_id_match="token", diff=_diff(SCREEN), **ARGS)
    assert _task_name_hits(out) == []
    out, _p, _rec = tm.run_iteration(tmp_path / "default", monkeypatch, gate_basis="legacy",
                                     diff=_diff(SCREEN), **ARGS)
    assert [v.pattern for v in _task_name_hits(out)] == ["080"]
    assert out.reverted and "Layer 2" in out.reason
