"""guard_canary_tasks: a pinned canary panel for ``_pick_guard_canaries`` (osworld-v2's pinned
branch). Empty (the default) runs MAIN's picker unchanged; set, the canaries are that list minus
the claimed tasks, capped at the guard count."""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline

PANEL = ["028", "030", "098", "009"]


def _pipe(monkeypatch, *, claimed=(), picked=("p1", "p2"), **cfg):
    monkeypatch.delenv("DARWINX_EVAL_GUARD_COUNT", raising=False)
    pipe = tm.pipe(claimed, **{"guard_enabled": True, "guard_canary_count": 4,
                               "pipeline_kind": "evolve", **cfg})
    pipe.passing_for_canary = ["p1", "p2", "p3"]
    pipe._guard_excluded_tasks = lambda: set()
    pipe._unreliable_guards = lambda: set()
    calls: list[dict] = []
    monkeypatch.setattr(pipeline.generalization, "pick_canary_tasks",
                        lambda **kw: calls.append(kw) or list(picked))
    return pipe, calls


def test_the_field_defaults_to_an_empty_panel() -> None:
    assert pipeline.PipelineConfig.__dataclass_fields__["guard_canary_tasks"].default_factory() == []


def test_empty_panel_runs_mains_picker(monkeypatch) -> None:
    pipe, calls = _pipe(monkeypatch)
    assert pipe._pick_guard_canaries(3) == ["p1", "p2"]
    assert len(calls) == 1 and calls[0]["k"] == 4 and calls[0]["rng_seed"] == "p1:3"


def test_pinned_panel_replaces_the_picker(monkeypatch) -> None:
    pipe, calls = _pipe(monkeypatch, guard_canary_tasks=list(PANEL))
    assert pipe._pick_guard_canaries(1) == PANEL
    assert calls == []


def test_pinned_panel_drops_claimed_and_empty_entries(monkeypatch) -> None:
    pipe, _ = _pipe(monkeypatch, claimed=["030"], guard_canary_tasks=["028", "", "030", "098"])
    assert pipe._pick_guard_canaries(1) == ["028", "098"]


def test_pinned_panel_is_capped_at_the_guard_count(monkeypatch) -> None:
    pipe, _ = _pipe(monkeypatch, guard_canary_tasks=list(PANEL), guard_canary_count=2)
    assert pipe._pick_guard_canaries(1) == PANEL[:2]
    monkeypatch.setenv("DARWINX_EVAL_GUARD_COUNT", "3")          # MAIN's existing widen knob
    assert pipe._pick_guard_canaries(1) == PANEL[:3]
    monkeypatch.setenv("DARWINX_EVAL_GUARD_COUNT", "0")
    assert pipe._pick_guard_canaries(1) == []


def test_all_claimed_panel_falls_through_to_the_picker(monkeypatch) -> None:
    pipe, calls = _pipe(monkeypatch, claimed=["028"], guard_canary_tasks=["028"])
    assert pipe._pick_guard_canaries(1) == ["p1", "p2"] and len(calls) == 1


@pytest.mark.parametrize("cfg", [{"guard_enabled": False}, {"guard_canary_count": 0}])
def test_guard_off_still_returns_nothing(monkeypatch, cfg) -> None:
    pipe, _ = _pipe(monkeypatch, guard_canary_tasks=list(PANEL), **cfg)
    assert pipe._pick_guard_canaries(1) == []


def test_resolver_preservation_set_wins_over_the_panel(monkeypatch) -> None:
    pipe, _ = _pipe(monkeypatch, guard_canary_tasks=list(PANEL), pipeline_kind="regression_resolve")
    pipe._sticky_canary = {"s1": 1}
    pipe._regression_preservation_tasks = lambda i: ["r1"]
    assert pipe._pick_guard_canaries(1) == ["s1", "r1"]
