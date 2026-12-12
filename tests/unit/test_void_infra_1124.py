"""R61 (core half): recompute a finished task_mean gate from the samples that count
(``evolve/gate_recompute.py``, was the osworld_v2 plugin's void_infra judge / recompute_rows /
recompute_gate) and feed ``iter_<i>_gate.recomputed.txt`` to the lineage history. state.db is
never written.

Ported from osworld-v2 (tests/unit/test_void_infra_1124.py). The eval.log scan and the voiding
(``scan``, ``--signals``) are the plugin's and not ported; a void sample here is FakeHooks'
``infra.json``. The extra child / parent jobs come from the gate record's ``job`` lines instead
of the plugin's ``evolvee_checkout.txt``."""
from __future__ import annotations

import hashlib
from functools import partial

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import gate_recompute as gr
from evolve import lineage_history as lh
from evolve import tree

HOOKS = tm.FakeHooks()


def test_judge_the_escalated_canary_case() -> None:
    # 901: 8 valid child samples, merged mean 0.51 vs parent 0.85 -> DOWN; 902: 3 valid after the
    # void -> insufficient, no verdict; 903 holds.
    rows = [("901", "canary", [0.0, 1.0, 0.0, 0.6, 0.0, 1.0, 0.5, 1.0], [1.0, 1.0, 0.8, 1.0, 1.0] + [1.0, 0.0, 1.0], 0),
            ("902", "canary", [1.0, 0.5, 0.0], [1.0, 1.0, 0.0, 1.0, 0.5], 5),
            ("903", "canary", [1.0] * 5, [1.0] * 5, 0)]
    lines, verdict = gr.judge(rows, k=5, margin=0.20, tol_of=lambda p: 0.05)
    assert lines[0].endswith("-> DOWN")
    assert lines[1] == ("902 role=canary child mean 0.50 (1/3) parent mean 0.70 (3/5) -> insufficient "
                        "(3 valid, infra-voided 5), no verdict")
    assert lines[2].endswith("-> holds")
    assert verdict.startswith("reject: canary down 901")


def e2e_world(tmp_path):
    """In miniature: canaries 901 (escalated) and 902 (infra-voided mini samples)."""
    base, tried = "b" * 40, "c" * 40
    mini = tm.job(tmp_path / "jobs" / "mini", {"901": [0.0, 1.0, 0.0, 0.6, 0.0], "902": [1.0] * 5})
    for n in range(5):                                       # the void: 902 has no valid mini sample
        (mini / "tasks" / f"902__s{n}" / "infra.json").write_text('{"kind": "state-cookie-missing"}')
    child_901 = tm.job(tmp_path / "jobs" / "canary_901", {"901": [1.0, 0.5, 1.0]})
    parent_901 = tm.job(tmp_path / "jobs" / "canary_901_parent", {"901": [1.0, 0.0, 1.0]})
    child_902 = tm.job(tmp_path / "jobs" / "canary_902", {"902": [1.0, 0.5, 0.0]})
    pj = tm.job(tmp_path / "parentjob", {"901": [1.0, 1.0, 0.8, 1.0, 1.0], "902": [1.0, 1.0, 0.0, 1.0, 0.5]})
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    tree.insert_node(conn, id="root0001", campaign="camp", branch_name="b", commit_sha=base, parent_id=None,
                     subset="s", status="completed", pipeline_id="p0", job_log_path=str(pj))
    tree.insert_node(conn, id="node0001", campaign="camp", branch_name="b", commit_sha=base,
                     parent_id="root0001", subset="s", status="no_change", pipeline_id="p1")
    tree.upsert_iteration_outcome(conn, campaign="camp", pipeline_id="p1", node_id="node0001", iteration=1,
                                  outcome="reverted_layer3", reason="canary", reverted_shas=[tried],
                                  mini_eval_job_path=str(mini), claimed_rewards={}, canary_tasks=["901", "902"])
    conn.commit()
    conn.close()
    db = tree.db_path_for(tmp_path / "camp", "camp")
    record = db.parent / "pipelines" / "p1" / "iter_1_gate.txt"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"mini_eval_job: {mini}\njob child {child_901}\njob parent {parent_901}\n"
                      f"job child {child_902}\n")
    return db


def test_recompute_gate_end_to_end_leaves_state_db_alone(tmp_path) -> None:
    db = e2e_world(tmp_path)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    path, lines = gr.recompute_gate(tmp_path, "camp", "node0001", sample_scores=HOOKS.sample_scores)
    assert path == db.parent / "pipelines" / "p1" / "iter_1_gate.recomputed.txt"
    text = "\n".join(lines)
    assert "901 role=canary child mean 0.51 (3/8) parent mean 0.85 (6/8) floor=0.650 -> DOWN" in text
    assert "902 role=canary child mean 0.50 (1/3) parent mean 0.70 (3/5) -> insufficient (3 valid, " \
           "infra-voided 5), no verdict" in text
    assert lines[-1] == "verdict: reject: canary down 901; claimed no_change"
    gr.write_record(path, lines)
    assert (db.parent / "pipelines" / "p1" / "iter_1_gate.txt").read_text().startswith("mini_eval_job:")
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_the_lineage_history_prefers_the_recomputed_record(tmp_path) -> None:
    db = e2e_world(tmp_path)
    rows = partial(gr.recompute_rows, sample_scores=HOOKS.sample_scores)
    gate, reason = lh.recomputed_gate(tmp_path, db, "node0001", "p1", 1, recompute_rows=rows)
    assert reason is None                                      # no recomputed record yet
    assert [(t, len(c)) for t, _r, c, _p in gate] == [("901", 8), ("902", 3)]
    gr.write_record(*gr.recompute_gate(tmp_path, "camp", "node0001", sample_scores=HOOKS.sample_scores))
    _gate, reason = lh.recomputed_gate(tmp_path, db, "node0001", "p1", 1, recompute_rows=rows)
    assert reason.startswith("recomputed gate (R61 infra void): reject: canary down 901")
    assert "902 infra-voided (3 valid, insufficient)" in reason


def test_the_gate_record_names_the_jobs_gate_recompute_reads(tmp_path) -> None:
    p = tm.pipe(["901"])
    written = {}
    p._write_stage = lambda name, text: (tmp_path / name).write_text(text)
    p._parent_ksample_pass_rate = lambda t: (1.0, 1.0, "x")
    p._parent_ksample_scores = lambda t: ([1.0] * 5, "x")
    p._gate_jobs = [("child", "/j/canary"), ("parent", "/j/canary_parent"), ("child", "/j/rerun")]
    outcome = tm.outcome({"901": [1.0]})
    outcome.mini_eval_job_dir = None
    p._write_gate_report(1, outcome, [])
    child, parent = gr.gate_jobs(tmp_path / "iter_1_gate.txt")
    assert [str(j) for j in child] == ["/j/canary", "/j/rerun"] and [str(j) for j in parent] == ["/j/canary_parent"]
    assert written == {}


def test_recompute_rows_reach_the_lineage_readers_only_under_task_mean() -> None:
    p = tm.pipe()
    rows = p._recompute_rows()
    assert rows.func is gr.recompute_rows and rows.keywords["sample_scores"] == p.hooks.sample_scores
    p.cfg.gate_basis = "legacy"
    assert p._recompute_rows() is None
    from pathlib import Path
    src = Path(pipeline.__file__).read_text()
    assert "recompute_gate(" not in src and "write_record(" not in src      # nothing recomputes on its own
