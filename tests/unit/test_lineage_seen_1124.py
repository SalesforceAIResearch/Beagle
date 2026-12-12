"""R50-4 / R55: the HELDOUT append checks every lineage node's exposure (rejected ones too), and
the prune dossier uses the lineage root when one is configured."""
from __future__ import annotations

import json
from types import SimpleNamespace

from tests.unit import task_mean_support as tm
from tests.unit import test_heldout_pending_1124 as r46
from tests.unit.test_lineage_history_1124 import (  # noqa: F401  (fixture)
    _git,
    lh,
    lineage_world,
    tree,
)

LF = r46.LF


def test_lineage_seen_reads_rejected_nodes_trace_stats_and_seen_commits(world) -> None:
    # aaaa0001 (chrome2, rejected): its trace_stats names teacher 002; its reverted commit a1
    # carries an empty SEEN.json; give bbbb0001's reverted commit a SEEN.json with 005.
    stats = tree.campaign_root(world["results"] / "chrome2", "chrome2") / "pipelines" / "p-aaaa0001"
    stats.mkdir(parents=True)
    (stats / "iter_1_trace_stats.txt").write_text("teacher_tasks=002,018\n\ntask=069 sample=069__s0 score=0.5\n")
    repo = world["repo"]
    _git(repo, "checkout", "-q", "--detach", world["root"])
    (repo / "memory" / "SEEN.json").write_text(json.dumps({"005__s1": [{"kind": "teacher"}]}))
    _git(repo, "commit", "-q", "-am", "seen")
    sha = _git(repo, "rev-parse", "HEAD")
    db = tree.db_path_for(world["results"] / "chrome2b", "chrome2b")
    conn = tree.connect(db)
    conn.execute("UPDATE iteration_outcomes SET reverted_shas_json = ? WHERE node_id = 'bbbb0001'",
                 (json.dumps([sha]),))
    conn.commit()
    ev = lh.lineage_seen(world["results"], root_commit=world["root"], repos=[str(repo)], files=LF)
    assert ev["002"] == ["aaaa0001 chrome2 teacher"]
    assert ev["069"] == ["aaaa0001 chrome2 trace"]
    assert ev["005"] == [f"bbbb0001 chrome2b SEEN.json@{sha[:8]}"]        # base_task applied


def test_an_append_task_seen_by_a_rejected_lineage_node_is_refused(tmp_path) -> None:
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: r46._frozen(), LF.seen_rel: "{}\n"})
    pipe, _calls = r46._pipe(repo, append=["002", "013"])
    pipe._lineage_seen = lambda: {"002": ["579cc8eb other-campaign teacher"]}
    outcome = SimpleNamespace(reason=None)
    assert pipe._stop_for_heldout(1, outcome) is True
    assert outcome.reason == "heldout_append_seen: 002"
    pipe2, _ = r46._pipe(repo, append=["013"])
    pipe2._lineage_seen = lambda: {"002": ["x"]}
    assert pipe2._stop_for_heldout(1, SimpleNamespace(reason=None)) is False      # 013 unseen


def test_an_unreadable_lineage_refuses_the_append(tmp_path) -> None:
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: r46._frozen(), LF.seen_rel: "{}\n"})
    pipe, _ = r46._pipe(repo, append=["013"])
    del pipe._lineage_seen                            # the real method
    pipe._results_root = lambda: (_ for _ in ()).throw(OSError("no results root"))
    outcome = SimpleNamespace(reason=None)
    assert pipe._stop_for_heldout(1, outcome) is True and outcome.reason == "heldout_append_seen: 013"


def test_the_prune_dossier_uses_the_lineage_root_only_when_configured(tmp_path, monkeypatch) -> None:
    repo, root = tm.skill_repo(tmp_path)
    k = tm.commit(repo, body="# chrome\n- K\n")
    parent = tm.commit(repo, body="# chrome\n- K\n- P\n")
    pipe = tm.lineage_pipe(repo)
    nodes = {"root": SimpleNamespace(id="root", parent_id=None, commit_sha=k),
             "parent": SimpleNamespace(id="parent", parent_id="root", commit_sha=parent)}
    pipe.parent_node = nodes["parent"]
    pipe._worktree_monet_dir = lambda: repo
    pipe._subtractive = lambda: True
    pipe._node_solved_tasks = lambda node: []
    monkeypatch.setattr(tm.pipeline.tree, "get_node", lambda conn, nid: nodes.get(nid))
    short = tm.pipeline.worktree.short_sha
    assert f"Campaign root: `{short(k)}`" in pipe._prune_dossier_block()        # MAIN: the campaign root
    pipe.cfg.lineage_root_commit = root
    assert f"Campaign root: `{short(root)}`" in pipe._prune_dossier_block()     # R55: the lineage root
