"""R24 (ported): with ``self_contrast_traces`` the analyze prompt gets, per claimed task the parent
passed 1..k-1 of k times, one passing and one failing parent sample side by side.

DarwinX picks the pair (here); ``hooks.proposer_traces("self_contrast")`` renders it and records
the pieces (SEEN entries, trace stats). Rewritten against :class:`task_mean_support.TraceHooks`.
"""
from __future__ import annotations

import re

import pytest

from tests.unit import task_mean_support as tm


def _heads(block: str) -> list[tuple[str, str, bool]]:
    return [(t, s, k == "PASSED") for t, k, s in
            re.findall(r"^#### contrast task (\S+) (PASSED|FAILED) sample (\S+)", block, flags=re.MULTILINE)]


def _pipe(tmp_path, outcomes, *, on=True):
    p = tm.lineage_world(tmp_path, parent_scores=outcomes, self_contrast_traces=on)
    p.claimed_tasks = list(outcomes)
    return p


def test_a_one_of_five_task_gets_the_section(tmp_path) -> None:
    p = _pipe(tmp_path, {"072": [0.0, 1.0, 0.0, 0.0, 0.0]})
    block = p._self_contrast_trace_block()
    assert _heads(block) == [("072", "072__s1", True), ("072", "072__s0", False)]
    assert [(x["sample"], x["passed"], x["included"]) for x in p._self_contrast_pieces] == [
        ("072__s1", True, True), ("072__s0", False, True)]
    (_block, ctx), = p.hooks.calls
    assert ctx["instructions"] == {"075": "Capture the page"}
    assert ctx["pairs"][0][0][3].endswith("072__s1/traj.jsonl")


@pytest.mark.parametrize("scores", [[0.0] * 5, [1.0] * 5, [0.875, 0.5, 0.0, 0.0, 0.2]])
def test_zero_or_all_passes_produce_no_section(tmp_path, scores) -> None:
    p = _pipe(tmp_path, {"043": scores})
    assert p._self_contrast_trace_block() == ""
    assert p._self_contrast_pieces == [] and p.hooks.calls == []


def test_only_the_variance_tasks_appear(tmp_path) -> None:
    p = _pipe(tmp_path, {"072": [1.0, 0.0, 0.0], "043": [0.0, 0.0, 0.0], "075": [1.0, 1.0, 0.0]})
    assert [t for t, _s, _p in _heads(p._self_contrast_trace_block())] == ["072", "072", "075", "075"]


def test_the_field_turns_it_off_and_defaults_off(tmp_path) -> None:
    p = _pipe(tmp_path, {"072": [0.0, 1.0, 0.0, 0.0, 0.0]}, on=False)
    assert p._self_contrast_trace_block() == "" and p.hooks.calls == []
    from beagle.algorithms.darwinx.config import DarwinXConfig
    assert DarwinXConfig.model_fields["self_contrast_traces"].default is None
    assert tm.pipeline.PipelineConfig.__dataclass_fields__["self_contrast_traces"].default is False


def test_the_pieces_feed_the_trace_stats_and_seen(tmp_path) -> None:
    p = _pipe(tmp_path, {"072": [0.0, 1.0, 0.0, 0.0, 0.0]})
    p._self_contrast_trace_block()
    stats = []
    p.prompts_dir_path = tmp_path
    p._write_stage = lambda name, body: stats.append((name, body))
    assert p._write_trace_stats(1, "prompt", None)
    (name, body), = stats
    assert name == "iter_1_trace_stats.txt"
    assert "self_contrast task=072 sample=072__s1 source=parent" in body
    rows = p._lineage_files().prompt_entries([], [], node="n1", pipeline="p1",
                                             self_contrast=p._self_contrast_pieces)
    assert [(t, r["kind"]) for t, r in rows] == [("072", "self_contrast")] * 2


def test_the_section_follows_the_analyze_prompt(tmp_path) -> None:
    def setup(q):
        q._hooks = tm.TraceHooks()
        q._parent_samples_and_job = lambda task: (
            [(task, f"{task}__s0", 1.0, "/fx/a"), (task, f"{task}__s1", 0.0, "/fx/b")], "/fx/job")
        q._proposer_excluded = lambda: set()

    golden = (tm.harness.GOLDEN_DIR / "prompts" / "prompt_analyze_evolve.txt").read_text()
    text = tm.render("analyze", tmp_path, setup=setup, self_contrast_traces=True)
    assert text.startswith(golden) and text[len(golden):].startswith("### Same task, pass vs fail\n")


def test_the_hparam_reaches_the_pipeline_config(tmp_path) -> None:
    from beagle.algorithms.darwinx._launch import build_pipeline_config
    cfg = build_pipeline_config(
        tm.pipeline.PipelineConfig, campaign="c", reports_root=tmp_path, repo_root=tmp_path,
        config_path=tmp_path / "c.yaml", evolver_model="m", subset_tasks=["072"],
        hparams={"self_contrast_traces": True})
    assert cfg.self_contrast_traces is True
