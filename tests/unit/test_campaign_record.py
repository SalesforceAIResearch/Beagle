"""Campaign record and skill disclosure (lineage_history).

Ported from osworld-v2 (``_campaign_record`` / ``_stamp_campaign_record`` / ``_git_head`` and
``_write_skill_disclosure`` / ``_skill_disclosure_records``; osworld-v2 only stubbed them in its
tests). The skill hashes cover ``_skill_files()``; the disclosed traces come from the pieces the
benchmark's ``proposer_traces`` reported and from ``sample_scores`` rows of the ancestor jobs; the
sidecar is a LineageFiles PROVENANCE.json. Off (the default): no notes column, no metadata key,
no sidecar."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import tree

TASK = "075"


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch):
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "t")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "t@t")


def _world(tmp_path, **cfg):
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    job = tm.sample_job(tmp_path / "jobs" / "parent", {TASK: [0.0, 1.0], "099": [0.0, 0.0]})
    tree.insert_node(conn, id="rootnode", campaign="camp", branch_name="b", commit_sha="a" * 40,
                     parent_id=None, subset="s", status="completed", pipeline_id="p0",
                     job_log_path=str(job))
    tree.insert_node(conn, id="child1", campaign="camp", branch_name="c", commit_sha="b" * 40,
                     parent_id="rootnode", subset="s", status="running", pipeline_id="p1")
    tree.upsert_node_eval(conn, campaign="camp", node_id="child1", eval_kind="subset_final",
                          subset_label="s", task_names=[TASK], metadata={"panel_size": 1})
    repo, base = tm.skill_repo(tmp_path)
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = logging.getLogger("campaign-record")
    p.conn = conn
    p.cfg = tm.cfg(**{"gate_basis": "legacy", "campaign": "camp", "lineage_history": True,
                      "cursor_model": "evolver-m", **cfg})
    p._hooks = tm.FakeHooks()
    p._skill_root = lambda: "memory"
    p.worktree = SimpleNamespace(monet_dir=str(repo))
    p.parent_node = tree.get_node(conn, "rootnode")
    p.child_node = tree.get_node(conn, "child1")
    p.pipeline_id = "p1"
    p.claimed_tasks = [TASK]
    return p, repo, base, job


def _trace(job: Path, sample: str) -> str:
    return str(job / "native" / "tasks" / sample / "traj.jsonl")


def test_the_record_names_skills_commits_prompts_lint_and_teachers(tmp_path) -> None:
    import hashlib
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "analyze.md").write_text("a")
    p, repo, base, _job = _world(tmp_path, prompt_dir=str(prompts))
    p._skill_teacher_files = [("028", "/fx/teacher/traj.jsonl")]
    p._edit_lint = {"result": "clean", "reasons": []}
    p._skill_disclosures = ["warn: anchor"]
    record = p._campaign_record()
    skill = (repo / "memory" / "chrome" / "SKILL.md").read_bytes()
    assert record["skill_sha256"] == {"memory/chrome/SKILL.md": hashlib.sha256(skill).hexdigest()}
    assert record["evolvee_commit"] == base and len(record["plugin_commit"]) in (0, 40)
    assert record["prompt_dir_sha"] and record["evolver_model"] == "evolver-m"
    assert record["teacher"] == [{"task": "028", "trace_path": "/fx/teacher/traj.jsonl"}]
    assert record["edit_lint"]["result"] == "clean"
    assert record["skill_disclosures"] == ["warn: anchor"]


def test_without_a_teacher_or_lint_the_record_says_so(tmp_path) -> None:
    p, *_ = _world(tmp_path)
    record = p._campaign_record()
    assert record["teacher"] == "none" and record["edit_lint"]["result"] == "not_run"
    assert record["prompt_dir_sha"] == ""


def test_stamp_merges_into_notes_and_the_eval_rows(tmp_path) -> None:
    p, *_ = _world(tmp_path)
    from evolve.repair import ensure_notes_column
    ensure_notes_column(p.conn)
    tree.update_node(p.conn, "child1", notes=json.dumps({"repair_of": "near1234"}))
    p._stamp_campaign_record()
    notes = json.loads(p.conn.execute("SELECT notes FROM nodes WHERE id = 'child1'").fetchone()[0])
    assert notes["repair_of"] == "near1234" and "skill_sha256" in notes
    ev = tree.node_search_eval(p.conn, campaign="camp", node_id="child1")
    assert ev.metadata["panel_size"] == 1 and "skill_sha256" in ev.metadata["campaign_record"]


def test_the_default_stamps_nothing_and_keeps_the_schema(tmp_path) -> None:
    p, *_ = _world(tmp_path, lineage_history=False)
    p._stamp_campaign_record()
    cols = {row[1] for row in p.conn.execute("PRAGMA table_info(nodes)").fetchall()}
    assert "notes" not in cols
    ev = tree.node_search_eval(p.conn, campaign="camp", node_id="child1")
    assert "campaign_record" not in ev.metadata


@pytest.mark.parametrize("on", [False, True])
def test_eval_rows_carry_the_record_only_with_lineage_history(tmp_path, on) -> None:
    p, *_ = _world(tmp_path, lineage_history=on, subset_label="s")
    result = SimpleNamespace(solved_tasks=[TASK], unsolved_tasks=[], partially_solved_tasks=[],
                             failed_task_names=[], task_names=[TASK], score=1.0, n_trials=1,
                             n_errors=0, job_dir=tmp_path, task_rewards={TASK: 1.0})
    ev = p._persist_node_eval_result(node_id="child1", eval_kind="mini_eval", result=result)
    assert ("campaign_record" in ev.metadata) is on
    assert ev.metadata["panel_size"] == 1


@pytest.mark.parametrize("on", [False, True])
def test_mark_done_stamps_only_with_lineage_history(tmp_path, monkeypatch, on) -> None:
    p, *_ = _world(tmp_path, lineage_history=on)
    stamped = []
    p._stamp_campaign_record = lambda: stamped.append(1)
    monkeypatch.setattr(pipeline.tree, "update_pipeline", lambda *a, **k: None)
    p._mark_done("completed")
    assert bool(stamped) is on


def test_disclosure_writes_provenance_beside_the_changed_skill(tmp_path) -> None:
    p, repo, base, job = _world(tmp_path)
    p._failing_pieces = [{"task": TASK, "sample": f"{TASK}__s0", "traj": _trace(job, f"{TASK}__s0"),
                          "included": True},
                         {"task": TASK, "sample": "x", "traj": "/fx/not-included", "included": False}]
    p._skill_teacher_files = [("028", "/fx/teacher/traj.jsonl")]
    tm.commit(repo, body="# chrome\n- step\n")
    skill_before = (repo / "memory" / "chrome" / "SKILL.md").read_text()
    p._write_skill_disclosure(base)
    sidecar = repo / "memory" / "chrome" / "PROVENANCE.json"
    traces = json.loads(sidecar.read_text())["traces"]
    assert traces == [{"task": "028", "path": "/fx/teacher/traj.jsonl"},
                      {"task": TASK, "path": _trace(job, f"{TASK}__s0")},
                      {"task": TASK, "path": _trace(job, f"{TASK}__s1")}]
    assert (repo / "memory" / "chrome" / "SKILL.md").read_text() == skill_before
    assert tm.git(repo, "status", "--porcelain") == ""                  # committed
    assert "PROVENANCE.json" in tm.git(repo, "show", "--name-only", "--format=", "HEAD")
    assert p._skill_provenance[0] == "provenance: 028 /fx/teacher/traj.jsonl"
    assert p._campaign_record()["skill_disclosures"][:1] == ["provenance: 028 /fx/teacher/traj.jsonl"]
    # The sidecar is lineage bookkeeping: the diff scans skip it.
    assert p._lineage_files().is_bookkeeping("memory/chrome/PROVENANCE.json")


def test_disclosure_without_a_changed_skill_writes_nothing(tmp_path) -> None:
    p, repo, base, _job = _world(tmp_path)
    tm.commit(repo, rel="harness/agent.py", body="x = 1\n")
    p._write_skill_disclosure(base)
    assert not list(repo.rglob("PROVENANCE.json"))


@pytest.mark.parametrize("fields,lane,called", [
    ({}, False, False),                                   # default: off
    ({"lineage_history": True}, False, True),
    ({"lineage_history": True}, True, False),             # lane nodes: skipped
])
def test_the_iteration_discloses_only_on_skill_nodes_with_lineage_history(
        tmp_path, monkeypatch, fields, lane, called) -> None:
    seen = []
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_write_skill_disclosure",
                        lambda self, base: seen.append(base))
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_is_lane_node", lambda self: lane)
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_lineage_files_on", lambda self: False)
    monkeypatch.setattr(pipeline.SelfEvolvePipeline, "_stamp_campaign_record", lambda self: None)
    tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", claimed={"T1": [1.0] * 3},
                     canaries={"C": [1.0] * 3}, parent={"T1": [0.0] * 3, "C": [1.0] * 3}, **fields)
    assert bool(seen) is called
