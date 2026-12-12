"""R52: a REPAIR child after a near-miss rejection of the previous sibling. Gate rules untouched.

Ported from osworld-v2 (``near_miss_repair=True``; scores through the FakeHooks). The failing /
passing trace sections of the repair block come from ``hooks.proposer_traces("repair")`` in
commit 4 and are not asserted here; the OSWorld template test is replaced by the prompt-slot test.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import repair, tree

C = "claimed"
K = "canary"


def _tol(parent):
    return 0.05


@pytest.mark.parametrize("rows,expected", [
    ([("043", C, [0.99] * 5, [0.95] * 5), ("028", K, [0.7] * 5, [1.0] * 5)], ["028"]),      # canary only
    ([("043", C, [0.99] * 5, [0.95] * 5), ("069", C, [0.50] * 5, [0.60] * 5)], ["069"]),    # active only
    ([("043", C, [0.95] * 5, [0.95] * 5), ("028", K, [0.7] * 5, [1.0] * 5)], None),         # no rise
    ([("043", C, [0.99] * 5, [0.95] * 5), ("069", C, [0.4] * 5, [0.6] * 5),
      ("028", K, [0.5] * 5, [1.0] * 5), ("030", K, [0.5] * 5, [1.0] * 5)], None),            # 3 broken
])
def test_the_trigger(rows, expected) -> None:
    assert repair.near_miss(rows, tol_of=_tol, margin=0.20) == expected


def _traj(path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "result.txt").write_text(label.split()[1] + "\n")
    path.write_text(json.dumps({"step_num": 1, "action": {"action_type": "click"}, "response": label}) + "\n")


def _world(tmp_path, *, sibling_notes=None, sibling_outcome="reverted_layer3", child_069=0.5):
    repo = tmp_path / "monet"
    (repo / "memory" / "calendar").mkdir(parents=True)
    tm.git(repo, "init", "-q")
    (repo / "memory" / "calendar" / "SKILL.md").write_text("# Calendar\n\nbase text\n")
    tm.git(repo, "add", "-A")
    tm.git(repo, "commit", "-q", "-m", "base")
    base = tm.git(repo, "rev-parse", "HEAD")
    (repo / "memory" / "calendar" / "SKILL.md").write_text("# Calendar\n\nnear-miss text\n")
    tm.git(repo, "commit", "-q", "-am", "near miss")
    tried = tm.git(repo, "rev-parse", "HEAD")
    tm.git(repo, "checkout", "-q", "--detach", base)
    jobs = tmp_path / "jobs"
    for n in range(5):
        _traj(jobs / "parent" / "tasks" / f"043__s{n}" / "traj.jsonl", f"base 0.95 043-{n}")
        _traj(jobs / "parent" / "tasks" / f"069__s{n}" / "traj.jsonl", f"base {1.0 if n == 0 else 0.5} 069-{n}")
        _traj(jobs / "parent" / "tasks" / f"028__s{n}" / "traj.jsonl", f"base 1.0 028-{n}")
        _traj(jobs / "mini" / "tasks" / f"043__s{n}" / "traj.jsonl", f"child 0.99 043-{n}")
        _traj(jobs / "mini" / "tasks" / f"069__s{n}" / "traj.jsonl", f"child {child_069} 069-{n}")
        _traj(jobs / "mini" / "tasks" / f"028__s{n}" / "traj.jsonl", f"child 1.0 028-{n}")
    conn = tree.connect(tree.db_path_for(tmp_path / "reports", "camp"))
    tree.insert_node(conn, id="base0001", campaign="camp", branch_name="b", commit_sha=base, parent_id=None,
                     subset="s", status="completed", pipeline_id="p0", job_log_path=str(jobs / "parent"))
    tree.insert_node(conn, id="miss0001", campaign="camp", branch_name="b", commit_sha=base,
                     parent_id="base0001", subset="s", status="no_change", pipeline_id="p1")
    if sibling_notes:
        repair.ensure_notes_column(conn)
        tree.update_node(conn, "miss0001", notes=json.dumps(sibling_notes))
    tree.upsert_iteration_outcome(conn, campaign="camp", pipeline_id="p1", node_id="miss0001", iteration=1,
                                  outcome=sibling_outcome, reason="gate", reverted_shas=[tried],
                                  mini_eval_job_path=str(jobs / "mini"),
                                  claimed_rewards={"043": 0.0, "069": 0.0}, canary_tasks=["028"])
    tree.insert_node(conn, id="next0001", campaign="camp", branch_name="b", commit_sha=base,
                     parent_id="base0001", subset="s", status="in_progress", pipeline_id="p2")
    pipe = _pipe(conn, repo, campaign="camp", reports_root=tmp_path / "reports", child="next0001",
                 parent="base0001", pipeline_id="p2")
    return pipe, repo, tried


def _pipe(conn, repo, *, campaign, reports_root, child, parent, pipeline_id):
    pipe = tm.lineage_pipe(repo, claimed=["043", "069"], near_miss_repair=True, campaign=campaign,
                           gate_tolerance="fixed", guard_canary_tasks=["028"],
                           subset_tasks=["043", "069", "028"], reports_root=reports_root)
    pipe.log = logging.getLogger("r52")
    pipe.conn = conn
    pipe.parent_node = tree.get_node(conn, parent)
    pipe.child_node = tree.get_node(conn, child)
    pipe.pipeline_id = pipeline_id
    return pipe


def _notes(conn, node):
    return json.loads(conn.execute("SELECT notes FROM nodes WHERE id = ?", (node,)).fetchone()[0])


def test_a_near_miss_sibling_makes_a_repair_child_gated_against_the_base(tmp_path, caplog) -> None:
    pipe, repo, _tried = _world(tmp_path)
    with caplog.at_level(logging.INFO):
        pipe._setup_repair_child()
    assert "repair child of miss0001 for 069" in caplog.text
    assert (repo / "memory" / "calendar" / "SKILL.md").read_text() == "# Calendar\n\nnear-miss text\n"
    assert pipe.parent_node.id == "base0001"                        # the gate compares against the base
    assert _notes(pipe.conn, "next0001") == {"repair_of": "miss0001"}
    text = pipe._repair_text
    assert text.startswith("### Repair child of miss0001")
    assert "+near-miss text" in text and "| 069 | claimed |" in text
    assert "because 069 dropped" in text


def test_repair_traces_are_recorded_in_seen(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path)
    pipe._seen_pending = []
    pipe._repair_pieces = [{"task": "069__s0", "traj": "/j/069__s0/traj.jsonl"}]
    pipe._note_seen_prompt()
    assert ("069", "repair_trace") in {(t, r["kind"]) for t, r in pipe._seen_pending}


def test_at_most_one_repair_per_rejected_node(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path)
    tree.insert_node(pipe.conn, id="rep00001", campaign="camp", branch_name="b", commit_sha="x",
                     parent_id="base0001", subset="s", status="no_change", pipeline_id="p9")
    repair.ensure_notes_column(pipe.conn)
    tree.update_node(pipe.conn, "rep00001", notes=json.dumps({"repair_of": "miss0001"}))
    assert pipe._repair_plan() is None


def test_a_rejected_repair_does_not_trigger_another(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path, sibling_notes={"repair_of": "older"})
    assert pipe._repair_plan() is None


def test_no_repair_without_a_rise_or_after_a_lint_reject(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path / "a", sibling_outcome="reverted_layer2")
    assert pipe._repair_plan() is None
    pipe2, repo2, _t = _world(tmp_path / "b", child_069=0.65)          # nothing broke -> no near miss
    assert pipe2._repair_plan() is None
    pipe2._setup_repair_child()
    assert pipe2._repair_text == "" and (repo2 / "memory/calendar/SKILL.md").read_text().endswith("base text\n")


def test_a_state_db_without_a_notes_column_is_still_read(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path)
    cols = {row[1] for row in pipe.conn.execute("PRAGMA table_info(nodes)")}
    assert "notes" not in cols                                        # MAIN's schema
    assert pipe._repair_plan()["node"] == "miss0001"


def test_the_repair_block_fills_its_prompt_slot(tmp_path) -> None:
    pipe, _repo, _tried = _world(tmp_path)
    pipe._repair_text = "### Repair child of miss0001"
    assert pipe._with_lineage_blocks({})["repair_block"] == "### Repair child of miss0001"
    pipe._save_prompt = lambda *a, **k: None
    assert pipe._append_lineage_blocks(1, "p").endswith("### Repair child of miss0001\n")
    pipe.cfg.near_miss_repair = False
    assert pipe._with_lineage_blocks({}) == {}
