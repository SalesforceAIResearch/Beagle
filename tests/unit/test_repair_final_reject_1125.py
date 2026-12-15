"""R71: a node kept at the gate but rejected by its subset final is a repair target."""
from __future__ import annotations

from tests.unit import test_repair_child_1124 as r52

tree, repair, tm = r52.tree, r52.repair, r52.tm


def _final_reject(tmp_path, regressed, child_043=0.99):
    pipe, _repo, tried = r52._world(tmp_path, sibling_outcome="kept", child_069=0.5)
    conn = pipe.conn
    if child_043 != 0.99:        # the gate saw no rise
        for n in range(5):
            r52._traj(tmp_path / "jobs" / "mini" / "tasks" / f"043__s{n}" / "traj.jsonl", f"child {child_043} 043-{n}")
    tree.update_node(conn, "miss0001", status="no_change", commit_sha=tried)
    final = tmp_path / "jobs" / "final"
    for n in range(5):
        r52._traj(final / "tasks" / f"069__s{n}" / "traj.jsonl", f"child 0.2 069-{n}")
        r52._traj(final / "tasks" / f"043__s{n}" / "traj.jsonl", f"child 1.0 043-{n}")
        r52._traj(final / "tasks" / f"028__s{n}" / "traj.jsonl", f"child 0.0 028-{n}")
    tree.upsert_node_eval(conn, campaign="camp", node_id="miss0001", eval_kind="subset_final", subset_label="s",
                          job_log_path=str(final), regressed_tasks=list(regressed))
    conn.commit()
    return pipe, tried, final


def _find(tmp_path, pipe, panel=("043", "069", "028")):
    return repair.find_target(tmp_path, base_commit=pipe.parent_node.commit_sha,
                              sample_scores=tm.FakeHooks().sample_scores,
                              parent_scores_of=lambda t: pipe._parent_ksample_scores(t)[0],
                              tol_of=lambda p: 0.05, margin=0.2, panel=list(panel))


def test_gate_keep_and_final_reject_is_a_target_with_the_finals_drops(tmp_path) -> None:
    pipe, tried, final = _final_reject(tmp_path, ["069", "028"])
    target, line = _find(tmp_path, pipe)
    assert line.startswith("target miss0001 (camp, final reject) broke: 069 028")
    assert target["tried"] == tried and target["mini_job"] == str(final) and target["source"] == "final reject"
    rows = {t: c for t, _r, c, _p in target["gate"]}
    assert rows["028"] == [0.0] * 5                            # the final's samples, not the mini-eval's


def test_three_final_drops_are_not_a_near_miss(tmp_path) -> None:
    pipe, _tried, _final = _final_reject(tmp_path, ["069", "028", "043"])
    target, line = _find(tmp_path, pipe)
    assert target is None and line == "skipped miss0001 (camp: final: 3 tasks dropped (069 028 043))"


def test_no_claim_rose_at_the_gate_is_skipped(tmp_path) -> None:
    pipe, _tried, _final = _final_reject(tmp_path, ["069"], child_043=0.95)
    target, line = _find(tmp_path, pipe)
    assert target is None and "final reject; no claim_rose at gate" in line


def test_the_panel_check_still_applies(tmp_path) -> None:
    pipe, _tried, _final = _final_reject(tmp_path, ["069", "028"])
    target, line = _find(tmp_path, pipe, panel=("043", "069"))
    assert target is None and "broke 069 028 outside this run's panel" in line


def test_the_repair_block_names_the_subset_final(tmp_path) -> None:
    pipe, _tried, _final = _final_reject(tmp_path, ["069"])
    target, _line = _find(tmp_path, pipe)
    text = pipe._repair_block(target)
    assert "rejected by its subset final eval (after the gate kept it) because 069 dropped" in text
    assert "Subset final of that node" in text
