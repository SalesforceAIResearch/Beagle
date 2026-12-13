"""R61 follow-up: void existing grading-infra episodes (never in a running campaign) and recompute
a gate record from the remaining samples."""
from __future__ import annotations

import json
import sqlite3

from beagle.benchmarks.osworld_v2 import void_infra as vi
from tests.unit.osworld_v2.test_state_cookie_infra import COOKIE


def _ep(root, camp, sample, log=COOKIE):
    d = root / camp / "_evals" / "_iso" / "x" / "runs" / "r1" / "native" / "a" / "tasks" / sample
    d.mkdir(parents=True)
    (d / "result.txt").write_text("0.0\n")
    (d / "eval.log").write_text(log)
    return d


def _running(root, camp, outcome="running", *, alive=True):
    import os
    import socket
    from datetime import datetime, timezone
    db = root / camp / "self_evolve" / camp / "state.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE iteration_outcomes (outcome TEXT, pipeline_id TEXT)")
    conn.execute("CREATE TABLE pipelines (id TEXT, host TEXT, pid INTEGER, heartbeat_at TEXT)")
    conn.execute("INSERT INTO iteration_outcomes VALUES (?, 'p1')", (outcome,))
    conn.execute("INSERT INTO pipelines VALUES ('p1', ?, ?, ?)",
                 (socket.gethostname().split(".")[0], os.getpid() if alive else 99999999,
                  datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()


def test_dry_run_lists_apply_voids_and_a_running_campaign_is_never_touched(tmp_path) -> None:
    a = _ep(tmp_path, "old", "904__s0")
    b = _ep(tmp_path, "live", "902__s0")
    _ep(tmp_path, "old", "904__s1", log="Returning state JSON directly\n")
    _running(tmp_path, "live")
    _running(tmp_path, "old", outcome="reverted_layer3")
    dry = {f.parent.name if False else f.name: action for f, _k, action in vi.scan(tmp_path)}
    assert dry == {"904__s0": "would void", "902__s0": "SKIPPED: live has a running iteration"}
    assert (a / "result.txt").exists()
    vi.scan(tmp_path, apply=True)
    assert not (a / "result.txt").exists() and json.loads((a / "infra.json").read_text())["kind"] == \
        "state-cookie-missing"
    assert (b / "result.txt").exists() and not (b / "infra.json").exists()
    assert [action for _f, _k, action in vi.scan(tmp_path) if _f == a] == ["already void"]




def e2e_world(tmp_path):
    """In miniature: canaries 901 (escalated) and 902 (infra-voided mini samples)."""
    from tests.unit.test_repair_child_1124 import tree

    def job(name, head, scores):
        j = tmp_path / "camp" / "_evals" / "_iso" / name / "runs" / "r" 
        (j / "native").mkdir(parents=True)
        (j / "native" / "evolvee_checkout.txt").write_text(f"repo@evolve-eval/iter_1_p1{name}-x HEAD={head}\n")
        for task, values in scores.items():
            for n, v in enumerate(values):
                d = j / "native" / "a" / "tasks" / f"{task}__s{n}{name[-1] if name != 'mini' else ''}"
                d.mkdir(parents=True)
                (d / "result.txt").write_text(f"{v}\n")
        return j

    base, tried = "b" * 40, "c" * 40
    mini = job("mini", tried, {"901": [0.0, 1.0, 0.0, 0.6, 0.0], "902": [1.0, 1.0, 1.0, 1.0, 1.0]})
    for n in range(5):                                       # the void: 902 has no valid mini sample
        d = mini / "native" / "a" / "tasks" / f"902__s{n}"
        (d / "result.txt").rename(d / "result.txt.void")
    child_901 = job("_canary_901", tried, {"901": [1.0, 0.5, 1.0]})
    parent_901 = job("_canary_901_parent", base, {"901": [1.0, 0.0, 1.0]})
    child_902 = job("_canary_9021", tried, {"902": [1.0, 0.5, 0.0]})
    pj = tmp_path / "parentjob"
    for task, vals in {"901": [1.0, 1.0, 0.8, 1.0, 1.0], "902": [1.0, 1.0, 0.0, 1.0, 0.5]}.items():
        for n, v in enumerate(vals):
            (pj / "tasks" / f"{task}__s{n}").mkdir(parents=True)
            (pj / "tasks" / f"{task}__s{n}" / "result.txt").write_text(f"{v}\n")
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    tree.insert_node(conn, id="root0001", campaign="camp", branch_name="b", commit_sha=base, parent_id=None,
                     subset="s", status="completed", pipeline_id="p0", job_log_path=str(pj))
    tree.insert_node(conn, id="node0001", campaign="camp", branch_name="b", commit_sha=base,
                     parent_id="root0001", subset="s", status="no_change", pipeline_id="p1")
    tree.upsert_iteration_outcome(conn, campaign="camp", pipeline_id="p1", node_id="node0001", iteration=1,
                                  outcome="reverted_layer3", reason="canary", reverted_shas=[tried],
                                  mini_eval_job_path=str(mini), claimed_rewards={}, canary_tasks=["901", "902"])
    conn.commit()
    # Merged code: the gate record names the escalation jobs gate_recompute reads (osworld-v2
    # found them by their _canary_* directory names).
    record = tree.db_path_for(tmp_path / "camp", "camp").parent / "pipelines" / "p1" / "iter_1_gate.txt"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"mini_eval_job: {mini}\njob child {child_901}\njob parent {parent_901}\n"
                      f"job child {child_902}\n")
    return conn


def test_recompute_gate_end_to_end(tmp_path, capsys) -> None:
    """Merged code: the CLI's --gate recompute is core gate_recompute fed by the plugin's
    sample_scores (result.txt; voided samples counted as void)."""
    e2e_world(tmp_path)
    assert vi.main([str(tmp_path), "--gate", "camp", "node0001"]) == 0
    text = capsys.readouterr().out
    assert "901 role=canary child mean 0.51 (3/8) parent mean 0.85 (6/8) floor=0.650 -> DOWN" in text
    assert "902 role=canary child mean 0.50 (1/3) parent mean 0.70 (3/5) -> insufficient (3 valid, " \
           "infra-voided 5), no verdict" in text
    assert text.rstrip().splitlines()[-1] == "verdict: reject: canary down 901; claimed no_change"
    assert not list(tmp_path.rglob("iter_1_gate.recomputed.txt"))          # dry run writes nothing
    vi.main([str(tmp_path), "--gate", "camp", "node0001", "--apply"])
    assert [p.name for p in tmp_path.rglob("iter_1_gate.recomputed.txt")] == ["iter_1_gate.recomputed.txt"]


def test_a_campaign_whose_launcher_is_gone_is_not_running(tmp_path) -> None:
    hit = _ep(tmp_path, "dead", "902__s0")
    _running(tmp_path, "dead", alive=False)          # 'running' row left by a dead pipeline (R67)
    assert [action for _f, _k, action in vi.scan(tmp_path)] == ["would void"]
    vi.scan(tmp_path, apply=True)
    assert (hit / "infra.json").is_file()


def test_the_recompute_uses_the_given_gate_tolerance(tmp_path, capsys) -> None:
    """Merged code: --tolerance (default fixed) replaces osworld-v2's campaign_tolerance, which
    read the campaign YAMLs under examples/evolution."""
    e2e_world(tmp_path)
    vi.main([str(tmp_path), "--gate", "camp", "node0001"])
    assert "(gate_tolerance fixed)" in capsys.readouterr().out
    vi.main([str(tmp_path), "--gate", "camp", "node0001", "--tolerance", "parent_sd"])
    assert "(gate_tolerance parent_sd)" in capsys.readouterr().out


def test_a_failed_pipeline_closes_its_running_iteration_row(tmp_path) -> None:
    import logging
    from tests.unit.test_repair_child_1124 import pipeline, tree
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    tree.insert_node(conn, id="n1", campaign="camp", branch_name="b", commit_sha="a" * 40, parent_id=None,
                     subset="s", status="in_progress", pipeline_id="p1")
    tree.upsert_iteration_outcome(conn, campaign="camp", pipeline_id="p1", node_id="n1", iteration=1,
                                  outcome="running", reason="")
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.conn, pipe.pipeline_id, pipe.log = conn, "p1", logging.getLogger("r67")
    pipe.child_node = tree.get_node(conn, "n1")
    pipe._mark_failed("'repair_block' is undefined")
    row = conn.execute("SELECT outcome, reason FROM iteration_outcomes WHERE pipeline_id = 'p1'").fetchone()
    assert tuple(row) == ("failed", "pipeline failed: 'repair_block' is undefined")
