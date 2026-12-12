"""R68(4): _mark_failed closes this pipeline's open ``running`` iteration_outcomes row."""
from __future__ import annotations

import logging

from tests.unit import task_mean_support as s

tree = s.pipeline.tree


def test_mark_failed_closes_the_running_row_only(tmp_path) -> None:
    p = s.pipeline.SelfEvolvePipeline.__new__(s.pipeline.SelfEvolvePipeline)
    p.conn = tree.connect(tmp_path / "state.db")
    p.log = logging.getLogger("r68")
    p.pipeline_id = "p1"
    p.child_node = None
    for pid, it, outcome in (("p1", 1, "kept"), ("p1", 2, "running"), ("p2", 1, "running")):
        p.conn.execute(
            "INSERT INTO iteration_outcomes (id, campaign, pipeline_id, iteration, outcome, created_at, "
            "updated_at) VALUES (?, 'c', ?, ?, ?, 't', 't')", (f"{pid}-{it}", pid, it, outcome))
    p.conn.commit()
    p._mark_failed("boom")
    rows = {(r[0], r[1]): (r[2], r[3]) for r in p.conn.execute(
        "SELECT pipeline_id, iteration, outcome, reason FROM iteration_outcomes")}
    assert rows[("p1", 2)] == ("failed", "pipeline failed: boom")
    assert rows[("p1", 1)][0] == "kept" and rows[("p2", 1)][0] == "running"
