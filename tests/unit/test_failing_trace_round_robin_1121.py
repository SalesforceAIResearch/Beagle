"""R3/R49-3 (ported, core part): with ``failing_claimed_traces`` the analyze prompt gets the claimed
tasks' failing samples from the parent's and its ancestors' eval jobs, tasks in ascending parent
mean (most headroom first, unknown last), rendered by ``hooks.proposer_traces("failing")``.

The per-trace and block caps and the round-robin cut are the benchmark's rendering
(osworld-v2's ``assemble_failing_traces``), not ported here. Rewritten against fake hooks.
"""
from __future__ import annotations

from tests.unit import task_mean_support as tm

tree = tm.pipeline.tree


def _pipe(tmp_path, **cfg):
    p = tm.lineage_world(tmp_path, parent_scores={"084": [0.0, 1.0, 0.5], "072": [0.0, 0.0, 1.0],
                                                  "043": [1.0, 1.0]}, failing_claimed_traces=True, **cfg)
    p.claimed_tasks = ["084", "072", "043", "034"]
    means = {"084": [0.0, 1.0, 0.5], "072": [0.0, 0.0, 1.0], "043": [1.0, 1.0]}
    p._parent_ksample_scores = lambda t: (list(means.get(t, [])), "stored")
    return p


def test_failing_samples_in_parent_mean_order(tmp_path) -> None:
    p = _pipe(tmp_path)
    block = p._failing_claimed_trace_block()
    (name, ctx), = p.hooks.calls
    assert name == "failing" and ctx["task_order"] == ["072", "084", "043", "034"]
    assert [(r[0], r[1], r[2]) for r in ctx["rows"]] == [
        ("084", "084__s0", 0.0), ("084", "084__s2", 0.5), ("072", "072__s0", 0.0), ("072", "072__s1", 0.0)]
    assert block.splitlines()[1:] == ["#### task 072 sample 072__s0", "#### task 072 sample 072__s1",
                                      "#### task 084 sample 084__s0", "#### task 084 sample 084__s2"]
    rows = p._lineage_files().prompt_entries(p._failing_pieces, [], node="n", pipeline="p")
    assert {t for t, r in rows if r["kind"] == "claimed"} == {"072", "084"}


def test_ancestor_jobs_count_and_void_samples_do_not(tmp_path) -> None:
    p = _pipe(tmp_path)
    grand = tm.sample_job(tmp_path / "jobs" / "grand", {"043": [0.0, 0.25]}, infra=("043__s1",))
    tree.insert_node(p.conn, id="grandnode", campaign="camp", branch_name="b", commit_sha="g" * 40,
                     parent_id=None, subset="s", status="completed", pipeline_id="p-1", job_log_path=str(grand))
    p.conn.execute("UPDATE nodes SET parent_id = 'grandnode' WHERE id = 'rootnode'")
    p.conn.commit()
    p.parent_node = tree.get_node(p.conn, "rootnode")
    p._failing_claimed_trace_block()
    assert [(r[0], r[1]) for r in p.hooks.calls[0][1]["rows"] if r[0] == "043"] == [("043", "043__s0")]


def test_off_by_default(tmp_path) -> None:
    p = _pipe(tmp_path)
    p.cfg.failing_claimed_traces = False
    assert p._failing_claimed_trace_block() == "" and p.hooks.calls == []


def test_the_blocks_follow_the_analyze_prompt_in_order(tmp_path) -> None:
    order = []

    def setup(q):
        q._skill_teacher_block = lambda: order.append("teacher") or "[teacher]"
        q._failing_claimed_trace_block = lambda: order.append("failing") or "[failing]"
        q._self_contrast_trace_block = lambda: order.append("contrast") or "[contrast]"

    golden = (tm.harness.GOLDEN_DIR / "prompts" / "prompt_analyze_evolve.txt").read_text()
    text = tm.render("analyze", tmp_path, setup=setup, failing_claimed_traces=True)
    assert text == golden + "[teacher][failing][contrast]" and order == ["teacher", "failing", "contrast"]
