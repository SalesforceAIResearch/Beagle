"""R52-2: the repair target is found lineage-wide (every state.db), on the current base commit."""
from __future__ import annotations

import json
import logging

from tests.unit import test_repair_child_1124 as r52

tree, repair, tm = r52.tree, r52.repair, r52.tm


def _campaign_b(tmp_path, pipe_a, *, base_commit=None):
    """A second campaign (own state.db, own root node id) on the same base commit, scanning the
    shared results root (``lineage_results_root``) that holds both campaigns' run dirs."""
    base = base_commit or pipe_a.parent_node.commit_sha
    conn = tree.connect(tree.db_path_for(tmp_path / "reportsB", "campB"))
    tree.insert_node(conn, id="baseB001", campaign="campB", branch_name="b", commit_sha=base, parent_id=None,
                     subset="s", status="completed", pipeline_id="q0",
                     job_log_path=pipe_a.parent_node.job_log_path)
    tree.insert_node(conn, id="nextB001", campaign="campB", branch_name="b", commit_sha=base,
                     parent_id="baseB001", subset="s", status="in_progress", pipeline_id="q1")
    pipe = r52._pipe(conn, pipe_a.worktree.monet_dir, campaign="campB", reports_root=tmp_path / "reportsB",
                     child="nextB001", parent="baseB001", pipeline_id="q1")
    pipe.cfg.lineage_results_root = str(tmp_path)          # the shared root holding A's and B's run dirs
    return pipe


def test_campaign_b_repairs_campaign_a_last_rejected_node(tmp_path, caplog) -> None:
    pipe_a, repo, _tried = r52._world(tmp_path)          # A: miss0001 near miss on base0001
    pipe_b = _campaign_b(tmp_path, pipe_a)
    with caplog.at_level(logging.INFO):
        pipe_b._setup_repair_child()
    assert "repair: target miss0001 (camp) broke: 069" in caplog.text
    assert "repair child of miss0001 for 069" in caplog.text
    assert (repo / "memory/calendar/SKILL.md").read_text().endswith("near-miss text\n")
    assert r52._notes(pipe_b.conn, "nextB001") == {"repair_of": "miss0001"}


def test_a_node_already_repaired_in_a_is_not_repaired_again_in_b(tmp_path, caplog) -> None:
    pipe_a, _repo, _tried = r52._world(tmp_path)
    repair.ensure_notes_column(pipe_a.conn)
    tree.update_node(pipe_a.conn, "next0001", notes=json.dumps({"repair_of": "miss0001"}))   # A repaired it
    pipe_b = _campaign_b(tmp_path, pipe_a)
    with caplog.at_level(logging.INFO):
        assert pipe_b._repair_plan() is None
    assert "repair: none (skipped miss0001 (camp: already repaired))" in caplog.text


def test_a_rejected_node_on_another_base_commit_is_ignored(tmp_path) -> None:
    pipe_a, _repo, _tried = r52._world(tmp_path)
    pipe_b = _campaign_b(tmp_path, pipe_a, base_commit="f" * 40)
    target, why = repair.find_target(tmp_path, base_commit="f" * 40, sample_scores=tm.FakeHooks().sample_scores,
                                     parent_scores_of=lambda t: [0.6] * 5, tol_of=lambda p: 0.05, margin=0.2)
    assert target is None and why == "no rejected node on this base commit"
    assert pipe_b._repair_plan() is None
