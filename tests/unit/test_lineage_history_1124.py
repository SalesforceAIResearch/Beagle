"""R44 A: the lineage history block for skill nodes (every campaign on one lineage root).

Ported from osworld-v2. The sample scores come from the FakeHooks (``tasks/<task>__s<n>/
result.txt``); the skill files are ``memory/*/SKILL.md`` (the caller's pathspec). The OSWorld
template placeholder test became a test of the prompt slot / append behaviour.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import lineage_history as lh
from evolve import tree
from evolve.lineage_files import LineageFiles

_job = tm.job
SCORES = tm.FakeHooks().sample_scores
PATHSPEC = "memory/*/SKILL.md"
KNOWN = ["069", "043", "028"]


def _git(repo: Path, *args: str) -> str:
    return tm.git(repo, *args)


def _commit(repo: Path, text: str, base: str) -> str:
    _git(repo, "checkout", "-q", "--detach", base)
    (repo / "memory" / "calendar" / "SKILL.md").write_text(text)
    _git(repo, "commit", "-q", "-am", text[:20])
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(name="world")
def lineage_world(tmp_path):
    repo = tmp_path / "evolvee"
    (repo / "memory" / "calendar").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "memory" / "calendar" / "SKILL.md").write_text("# Calendar\n\nRead the source.\n")
    (repo / "memory" / "SEEN.json").write_text("{}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "root")
    root = _git(repo, "rev-parse", "HEAD")
    a1 = _commit(repo, "# Calendar\n\nTry A: one entry per date.\n", root)
    b1 = _commit(repo, "# Calendar\n\nTry B: write then read back.\n", root)
    c1 = _commit(repo, "# Calendar\n\nTry C on top of A.\n", a1)
    results = tmp_path / "results"
    jobs = tmp_path / "jobs"
    parent_scores = {"069": [0.6, 0.6, 0.5, 0.6, 0.6], "043": [0.95] * 5, "028": [1.0] * 5}

    def campaign(name, root_commit, nodes):
        db = tree.db_path_for(results / name, name)
        conn = tree.connect(db)
        root_job = _job(jobs / f"{name}_root", parent_scores)
        tree.insert_node(conn, id=f"{name}-root", campaign=name, branch_name="b", commit_sha=root_commit,
                         parent_id=None, subset="s", status="completed", pipeline_id="p0",
                         job_log_path=str(root_job))
        for node_id, parent_id, outcome, tried, child_scores, when in nodes:
            tree.insert_node(conn, id=node_id, campaign=name, branch_name="b", commit_sha=root_commit,
                             parent_id=parent_id, subset="s", status="no_change", pipeline_id=f"p-{node_id}")
            mini = _job(jobs / node_id, child_scores) if child_scores else None
            tree.upsert_iteration_outcome(
                conn, campaign=name, pipeline_id=f"p-{node_id}", node_id=node_id, iteration=1,
                outcome=outcome, reason="guard tripped", reverted_shas=[tried],
                mini_eval_job_path=str(mini) if mini else None,
                claimed_rewards={"069": 0.0, "043": 0.0}, canary_tasks=["028"])
            conn.execute("UPDATE iteration_outcomes SET created_at = ? WHERE node_id = ?", (when, node_id))
            conn.commit()
        return conn

    campaign("chrome2", root, [("aaaa0001", "chrome2-root", "reverted_layer3", a1,
                                {"069": [0.5] * 5, "043": [0.79] * 5, "028": [1.0] * 5}, "2026-11-23T01:00")])
    lint_dir = tree.campaign_root(results / "chrome2b", "chrome2b") / "pipelines" / "p-bbbb0001"
    campaign("chrome2b", root, [("bbbb0001", "chrome2b-root", "reverted_layer2", b1, None, "2026-11-23T05:00")])
    lint_dir.mkdir(parents=True, exist_ok=True)
    (lint_dir / "iter_1_lint.txt").write_text(
        "reject\nmemory/calendar/SKILL.md: copies claimed instruction text (1 n-gram(s))\n"
        "memory/calendar/SKILL.md: n-gram 'dated reminder listed deadline' from claimed task 043\n")
    # A newer attempt on a different parent (a descendant of the root).
    campaign("chrome3", a1, [("cccc0001", "chrome3-root", "reverted_layer3", c1,
                              {"069": [0.6] * 5, "043": [0.95] * 5, "028": [1.0] * 5}, "2026-11-23T09:00")])
    return {"repo": repo, "results": results, "root": root, "a1": a1}


def collect(world, **kw):
    kw.setdefault("root_commit", world["root"])
    kw.setdefault("mask", lambda text: lh.mask_task_ids(text, KNOWN))
    return lh.collect(world["results"], repos=[str(world["repo"])], sample_scores=SCORES,
                      skill_pathspec=PATHSPEC, **kw)


def test_two_campaigns_on_one_root_are_listed_same_parent_first(world) -> None:
    attempts = collect(world)
    assert {a.node for a in attempts} == {"aaaa0001", "bbbb0001", "cccc0001"}
    text, shown = lh.render(attempts, same_parent_commit=world["root"])
    assert shown == 3 and text.startswith("### Lineage history\n\n" + lh.HEADER)
    # R49: gate-evaluated nodes first (same parent, then the other parent), then the lint reject.
    order = [text.index(f"node {n}") for n in ("aaaa0001", "cccc0001", "bbbb0001")]
    assert order == sorted(order)
    assert "#### node bbbb0001 (chrome2b): lint reject" in text
    # R59: the rule and the offending n-gram, never the task id.
    assert ("Reason: lint reject: rule 1 (copied instruction words) in memory/calendar/SKILL.md: "
            "'dated reminder listed deadline' (words shared with a claimed task)") in text
    assert "043" not in text.split("bbbb0001")[1].split("####")[0]
    assert "Reason: gate down: 069 0.500<0.530, 043 0.790<0.900." in text
    assert "+Try A: one entry per date." in text and "SEEN.json" not in text


def test_gate_numbers_equal_the_gate_record(world) -> None:
    from beagle.algorithms.darwinx.vendor.evolve.gate_units import format_mean
    a = next(x for x in collect(world) if x.node == "aaaa0001")
    rows = {task: (role, format_mean(c), format_mean(p)) for task, role, c, p in a.gate}
    assert rows["069"] == ("claimed", "mean 0.50 (0/5)", "mean 0.58 (0/5)")
    assert rows["028"] == ("canary", "mean 1.00 (5/5)", "mean 1.00 (5/5)")
    text = lh.render_one(a)
    assert "| 069 | claimed | mean 0.50 (0/5) | mean 0.58 (0/5) |" in text


def test_the_pipeline_parent_walk_is_the_same_function() -> None:
    src = (Path(lh.__file__).with_name("pipeline.py")).read_text()
    body = src[src.index("    def _parent_ksample_scores"):src.index("    def _parent_ksample_pass_rate")]
    assert "return ancestor_scores(self.parent_node" in body
    assert "from .gate_units import ancestor_scores" in Path(lh.__file__).read_text()


def test_cap_is_respected_and_says_so(world) -> None:
    attempts = collect(world)
    text, shown = lh.render(attempts, same_parent_commit=world["root"], cap=900)
    assert len(text) <= 900 + 120 and shown < 3 and "(cut at 900 chars" in text


def test_seen_entries_are_prior_attempt_with_no_new_tasks(world) -> None:
    attempts = collect(world)
    rows = LineageFiles("memory").prior_attempt_entries(attempts, node="child", pipeline="p")
    assert {r["kind"] for _t, r in rows} == {"prior_attempt"}
    assert {t for t, _r in rows} <= {"069", "043", "028"}          # gate-table tasks only
    assert {r["prior_node"] for _t, r in rows} == {"aaaa0001", "cccc0001"}
    assert all(r["trace_path"] is None for _t, r in rows)


def test_a_pipeline_that_failed_before_its_mini_eval_is_not_listed(world) -> None:
    db = tree.db_path_for(world["results"] / "chrome2b", "chrome2b")
    conn = tree.connect(db)
    conn.execute("UPDATE iteration_outcomes SET outcome = 'failed', mini_eval_job_path = NULL "
                 "WHERE node_id = 'bbbb0001'")
    conn.commit()
    assert "bbbb0001" not in {a.node for a in collect(world)}


def test_heldout_tables_need_a_commit_lookup(world, tmp_path) -> None:
    child = _job(tmp_path / "results" / "heldout_child", {"009": [0.4] * 3})
    parent = _job(tmp_path / "results" / "heldout_parent", {"009": [0.2] * 3})
    assert all(not a.heldout for a in collect(world))                   # no lookup: no tables
    jobs = lh.heldout_jobs(world["results"], lambda run: {"heldout_child": world["a1"],
                                                          "heldout_parent": world["root"]}.get(run.name, ""))
    assert jobs == {world["a1"]: child, world["root"]: parent}
    a = next(x for x in collect(world, heldout_jobs=jobs) if x.node == "aaaa0001")
    assert a.heldout == [("009", [0.4] * 3, [0.2] * 3)]


def test_mask_task_ids_only_masks_whole_tokens() -> None:
    assert lh.mask_task_ids("task 043 in 1043 and '043'", ["043"]) == "task <task id> in 1043 and '<task id>'"
    assert lh.mask_task_ids("x", []) == "x"


# --- the pipeline ----------------------------------------------------------------------------

def _history_pipe(world, **cfg):
    pipe = tm.lineage_pipe(world["repo"], claimed=["069", "043"], lineage_history=True,
                           guard_canary_tasks=["028"], reports_root=world["results"] / "chrome9", **cfg)
    pipe.parent_node = SimpleNamespace(id="chrome2-root", commit_sha=world["root"], parent_id=None,
                                       job_log_path=None)
    pipe._parent_ksample_scores = lambda task: ([0.6] * 5, "stub")
    return pipe


def test_compute_lineage_history_reads_every_campaign_under_the_results_root(world) -> None:
    pipe = _history_pipe(world, lineage_root_commit=world["root"],
                         lineage_results_root=str(world["results"]))
    pipe._compute_lineage_history(1)
    text = pipe._lineage_history_text
    assert text.startswith("### Tasks of this run") and "### Lineage history" in text
    assert pipe._lineage_history_nodes == 3
    assert "043" not in text.split("bbbb0001")[1].split("####")[0]       # masked in the lint row
    assert {a.node for a in pipe._lineage_history_attempts} == {"aaaa0001", "bbbb0001", "cccc0001"}


def test_the_blocks_fill_a_template_slot_or_are_appended_once(world) -> None:
    pipe = _history_pipe(world)
    pipe._save_prompt = lambda *a, **k: None
    pipe._lineage_history_text, pipe._repair_text = "### Lineage history\nX", ""
    assert pipe._with_lineage_blocks({})["lineage_history_block"] == "### Lineage history\nX"
    assert "repair_block" not in pipe._with_lineage_blocks({})              # near_miss_repair unset
    assert pipe._append_lineage_blocks(1, "prompt").endswith("### Lineage history\nX\n")
    placed = "head\n### Lineage history\nX\ntail"
    assert pipe._append_lineage_blocks(1, placed) == placed
