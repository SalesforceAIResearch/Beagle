"""R49: stopped nodes, gate-before-lint ordering, column headers (lineage history).

Ported from osworld-v2. Where a stopped pipeline left its partial mini-eval job is the
benchmark's business, so the test passes ``partial_job``; without it stopped nodes are not
listed. The failing-trace and teacher parts of R49 (items 3, 4) belong to commit 4.
"""
from __future__ import annotations

import json
import os
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tests.unit.test_lineage_history_1124 import (  # noqa: F401
    _job,
    collect,
    lh,
    lineage_world,
    tree,
)


def _iso(delta_min: float) -> str:
    return (datetime.now(UTC) + timedelta(minutes=delta_min)).isoformat().replace("+00:00", "Z")


def _running_node(world, name, node_id, *, committed, alive, done=3, stage="mini_eval"):
    results = world["results"]
    conn = tree.connect(tree.db_path_for(results / name, name))
    root_job = _job(Path(str(results)) / f"jobs_{name}" / "root", {"069": [0.6] * 5, "028": [1.0] * 5})
    tree.insert_node(conn, id=f"{name}-root", campaign=name, branch_name="b", commit_sha=world["root"],
                     parent_id=None, subset="s", status="completed", pipeline_id="p0", job_log_path=str(root_job))
    tree.insert_node(conn, id=node_id, campaign=name, branch_name="b", commit_sha=world["root"],
                     parent_id=f"{name}-root", subset="s", status="in_progress", pipeline_id=f"p-{node_id}")
    tree.upsert_iteration_outcome(conn, campaign=name, pipeline_id=f"p-{node_id}", node_id=node_id,
                                  iteration=1, stage=stage, outcome="running",
                                  committed_shas=[committed] if committed else [], canary_tasks=["028"])
    conn.execute("INSERT INTO pipelines (id, campaign, selected_tasks_json, status, host, pid, heartbeat_at, "
                 "started_at) VALUES (?, ?, ?, 'evolving', ?, ?, ?, ?)",
                 (f"p-{node_id}", name, json.dumps(["069"]), socket.gethostname().split(".")[0],
                  os.getpid() if alive else 999999, _iso(-1 if alive else -90), _iso(-120)))
    conn.commit()
    return _job(results / name / "partial" / node_id, {"069": [0.4] * done, "028": [1.0]})


def test_a_stopped_node_with_a_commit_is_listed_with_partial_means(world) -> None:
    jobs = {
        "dddd0001": _running_node(world, "stopped", "dddd0001", committed=world["a1"], alive=False),
        "eeee0001": _running_node(world, "live", "eeee0001", committed=world["a1"], alive=True),
        "ffff0001": _running_node(world, "early", "ffff0001", committed=None, alive=False, stage="analyze"),
    }
    seen_calls = []

    def partial_job(run_dir, iteration, pipeline_id):
        seen_calls.append((Path(run_dir).name, iteration, pipeline_id))
        return jobs[pipeline_id[2:]], 4, 6

    assert "dddd0001" not in {a.node for a in collect(world)}           # no lookup: not listed
    by = {a.node: a for a in collect(world, partial_job=partial_job)}
    assert "eeee0001" not in by and "ffff0001" not in by
    assert seen_calls == [("stopped", 1, "p-dddd0001")]
    a = by["dddd0001"]
    assert a.outcome == "stopped at 4/6 samples"
    assert "partial" in a.reason
    from beagle.algorithms.darwinx.vendor.evolve.gate_units import format_mean
    rows = {t: (role, format_mean(c)) for t, role, c, _p in a.gate}
    assert rows["069"] == ("claimed", "mean 0.40 (0/3)") and rows["028"] == ("canary", "mean 1.00 (1/1)")
    assert "+Try A: one entry per date." in a.diff


def test_gate_nodes_come_before_lint_rejects_and_the_cut_line_names_classes(world) -> None:
    attempts = collect(world)
    ordered = lh.order(attempts, world["root"])
    assert [lh.attempt_class(a) for a in ordered] == ["gate", "gate", "lint reject"]
    text, shown = lh.render(attempts, same_parent_commit=world["root"], cap=1400)
    assert shown < 3 and "not shown: " in text
    tail = text.rsplit("not shown: ", 1)[1]
    assert "lint reject" in tail


def test_tables_have_header_rows_naming_the_columns() -> None:
    a = lh.Attempt(node="n", campaign="c", parent=None, parent_commit="p", tried_commit="t",
                   outcome="gate rejected", reason="x", created_at="",
                   gate=[("069", "claimed", [0.5] * 5, [0.6] * 5)], heldout=[("009", [0.4], [0.3])])
    text = lh.render_one(a)
    assert "| task | role | child mean (x/k) | parent mean (x/k) |" in text
    assert "| task | child mean (x/k) | parent mean (x/k) |" in text


def test_hypothesis_is_quoted_from_the_plan(world) -> None:
    plan = tree.campaign_root(world["results"] / "chrome2", "chrome2") / "prompts" / "p-aaaa0001"
    plan.mkdir(parents=True)
    (plan / "iter_1_plan.md").write_text("# Plan\n\n## Hypothesis\nOne entry per date fixes it.\n\n## Steps\nx\n")
    a = next(x for x in collect(world) if x.node == "aaaa0001")
    assert a.hypothesis == "One entry per date fixes it."
    assert "Hypothesis: One entry per date fixes it." in lh.render_one(a)
