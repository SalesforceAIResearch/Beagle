"""R45 (ported): the pass side of a self-contrast pair may come from an earlier child of the
lineage (rejected ones included) when the parent never passed, on the parent job's protocol.
Rewritten against fake hooks; the protocol is the job's model, agent and scalar benchmark options."""
from __future__ import annotations

import json
import logging

from tests.unit import task_mean_support as tm
from tests.unit.test_self_contrast_1123 import _heads


def _pipe(tmp_path, *, parent_scores, child_scores, child_model="m-1", heldout=(), **kw):
    return tm.lineage_world(tmp_path, parent_scores=parent_scores, child_scores=child_scores,
                            child_model=child_model, self_contrast_traces=True,
                            lineage_heldout_tasks=list(heldout) or None, **kw)


def test_parent_zero_passes_pairs_with_an_earlier_childs_pass(tmp_path, caplog) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0] * 5})
    with caplog.at_level(logging.INFO):
        block = p._self_contrast_trace_block()
    assert _heads(block) == [("075", "075__s0", True), ("075", "075__s0", False)]
    assert "#### contrast task 075 PASSED sample 075__s0 from earlier child child6c9 (not the parent)" in block
    (_b, ctx), = p.hooks.calls
    passing, failing = ctx["pairs"][0]
    assert "/jobs/child/" in passing[3] and "/jobs/parent/" in failing[3]
    assert [x["source"] for x in p._self_contrast_pieces] == ["child:child6c9", "parent"]
    rows = p._lineage_files().prompt_entries([], [], node="newchild", pipeline="p2",
                                             self_contrast=p._self_contrast_pieces)
    assert [r.get("source_node") for _t, r in rows] == ["child6c9", None]
    assert "from earlier child child6c9" in caplog.text


def test_a_parent_pass_is_preferred(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [1.0, 0.0, 0.0, 0.0, 0.0]}, child_scores={"075": [1.0] * 5})
    p._self_contrast_trace_block()
    assert [x["source"] for x in p._self_contrast_pieces] == ["parent", "parent"]


def test_a_child_on_another_model_is_not_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0] * 5}, child_model="m-2")
    assert p._self_contrast_trace_block() == "" and p._self_contrast_pieces == []
    assert "no earlier lineage child has a pass" in p._self_contrast_no_pair["075"]


def test_a_job_without_a_run_config_is_not_paired(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0] * 5})
    (tmp_path / "jobs" / "parent" / "run.beagle.json").unlink()
    assert p._self_contrast_trace_block() == ""


def test_void_child_samples_are_not_used(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0]})
    (tmp_path / "jobs" / "child" / "native" / "tasks" / "075__s0" / "infra.json").write_text("{}")
    assert p._self_contrast_trace_block() == ""


def test_held_out_and_excluded_tasks_are_never_paired(tmp_path) -> None:
    for name, kw in (("held", {"heldout": ["075"]}), ("canary", {"guard_canary_tasks": ["075"]}),
                     ("excluded", {"teacher_exclude": ["075"]})):
        p = _pipe(tmp_path / name, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0] * 5}, **kw)
        assert p._self_contrast_trace_block() == "", name
        assert p.hooks.calls == []


def test_a_sample_the_child_ran_as_a_canary_is_used_when_the_task_is_claimed(tmp_path) -> None:
    p = _pipe(tmp_path, parent_scores={"075": [0.0] * 5}, child_scores={"075": [1.0] * 5})
    p.conn.execute("UPDATE iteration_outcomes SET claimed_rewards_json = ?, canary_tasks_json = ? "
                   "WHERE node_id = 'child6c97'", (json.dumps({"069": 0.0}), json.dumps(["075"])))
    p.conn.commit()
    assert "from earlier child child6c9" in p._self_contrast_trace_block()
