"""R52-2 addendum: the repair line names the target and why every other candidate on the base was
skipped; the target's broken tasks must be in this run's active + canary panel. (The dry-run
line is launcher output in campaign_rules and is not ported.)"""
from __future__ import annotations

from tests.unit import test_repair_child_1124 as r52

tree, repair, tm = r52.tree, r52.repair, r52.tm


def _sibling(pipe, tmp_path, node, *, outcome, when, child_043=0.99):
    jobs = tmp_path / "jobs" / node
    for n in range(5):
        r52._traj(jobs / "tasks" / f"043__s{n}" / "traj.jsonl", f"child {child_043} 043-{n}")
        r52._traj(jobs / "tasks" / f"069__s{n}" / "traj.jsonl", f"child 0.5 069-{n}")
    base = pipe.parent_node.commit_sha
    tree.insert_node(pipe.conn, id=node, campaign="camp", branch_name="b", commit_sha=base,
                     parent_id="base0001", subset="s", status="no_change", pipeline_id=f"p-{node}")
    tree.upsert_iteration_outcome(pipe.conn, campaign="camp", pipeline_id=f"p-{node}", node_id=node,
                                  iteration=1, outcome=outcome, reason="x", reverted_shas=["a" * 40],
                                  mini_eval_job_path=str(jobs) if outcome == "reverted_layer3" else None,
                                  claimed_rewards={"043": 0.0, "069": 0.0}, canary_tasks=["028"])
    pipe.conn.execute("UPDATE iteration_outcomes SET created_at = ? WHERE node_id = ?", (when, node))
    pipe.conn.commit()


def _find(tmp_path, pipe, panel=None, **kw):
    kw.setdefault("parent_scores_of", lambda t: pipe._parent_ksample_scores(t)[0])
    return repair.find_target(tmp_path, base_commit=pipe.parent_node.commit_sha,
                              sample_scores=tm.FakeHooks().sample_scores,
                              tol_of=lambda p: 0.05, margin=0.2, panel=panel, **kw)


def test_newer_non_near_misses_are_skipped_with_reasons_and_the_target_falls_back(tmp_path) -> None:
    pipe, _repo, _tried = r52._world(tmp_path)
    pipe.conn.execute("UPDATE iteration_outcomes SET created_at = '2026-11-24T01:00:00' WHERE node_id = 'miss0001'")
    _sibling(pipe, tmp_path, "lint0001", outcome="reverted_layer2", when="2026-11-24T03:00:00")
    _sibling(pipe, tmp_path, "flat0001", outcome="reverted_layer3", when="2026-11-24T02:00:00", child_043=0.95)
    target, line = _find(tmp_path, pipe, panel=["043", "069", "028"])
    assert target["node"] == "miss0001"
    assert line == ("target miss0001 (camp) broke: 069; skipped lint0001 (camp: lint reject); "
                    "skipped flat0001 (camp: no claim_rose)")


def test_a_target_that_broke_a_task_outside_the_panel_is_skipped(tmp_path) -> None:
    pipe, _repo, _tried = r52._world(tmp_path)
    target, line = _find(tmp_path, pipe, panel=["043", "028"])            # 069 in no pool here
    assert target is None
    assert line == "skipped miss0001 (camp: broke 069 outside this run's panel)"
    assert _find(tmp_path, pipe, panel=["069"])[0]["node"] == "miss0001"


def test_rows_without_base_samples_are_named(tmp_path) -> None:
    pipe, _repo, _tried = r52._world(tmp_path)
    target, line = _find(tmp_path, pipe, parent_scores_of=lambda t: [] if t == "043" else [0.6] * 5)
    assert target is None and line == "skipped miss0001 (camp: no claim_rose; no base samples for 043)"


def test_merged_rows_replace_the_mini_eval_rows_when_a_recompute_is_given(tmp_path) -> None:
    pipe, _repo, _tried = r52._world(tmp_path)

    def recompute_rows(results_root, campaign, node_id, *, pipeline_id, iteration):
        assert (campaign, node_id, pipeline_id, iteration) == ("reports", "miss0001", "p1", 1)
        return ([("043", "claimed", [0.99] * 8, [0.95] * 8, 0), ("069", "claimed", [0.6] * 8, [0.6] * 8, 0),
                 ("028", "canary", [0.5] * 8, [1.0] * 8, 0)],)

    target, line = _find(tmp_path, pipe, panel=["043", "069", "028"], recompute_rows=recompute_rows)
    assert target["tasks"] == ["028"] and line.startswith("target miss0001 (camp) broke: 028")
