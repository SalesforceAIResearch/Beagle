"""R70 (claim_active_failing_only): claimed tasks only from failing ACTIVE tasks; the unclaimed
active tasks stay in the mini-eval as rows of the pinned canary panel. Off (the default): MAIN's
claim pool.

Ported from osworld-v2 (tests/unit/test_claim_active_only_1124.py). The prompt / dry-run checks
are campaign-side and not ported; the pinned panel alone (guard_canary_tasks) is tested in
test_guard_canary_tasks_pinned.py."""
from __future__ import annotations

import logging

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import tree

ACTIVE = ["070", "072", "045", "068"]
CANARIES = ["028", "030", "098", "009"]
PARENT = {"070": [0.9, 1.0, 0.8, 0.9, 0.8], "072": [1.0, 1.0, 0.6, 0.9, 0.9], "045": [1.0] * 5,
          "068": [1.0, 1.0, 0.0, 1.0, 1.0], "028": [1.0, 0.0, 1.0, 1.0, 1.0], "030": [1.0] * 5,
          "098": [0.4] * 5, "009": [0.37] * 5}


def _pipe(tmp_path, monkeypatch, n=4, *, on=True):
    monkeypatch.setenv("DARWINX_EVAL_PRIORITY_TASKS", ",".join(ACTIVE))
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    tree.insert_node(conn, id="base", campaign="camp", branch_name="b", commit_sha="a" * 40, parent_id=None,
                     subset="s", status="completed", pipeline_id="p0")
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.conn, pipe.pipeline_id, pipe.log = conn, "p1", logging.getLogger("r70")
    pipe.parent_node = tree.get_node(conn, "base")
    pipe._hooks = tm.FakeHooks()
    pipe.claimed_tasks = []
    pipe.cfg = tm.cfg(pipeline_kind="evolve", campaign="camp", subset_label="s", n_failure_tasks=n,
                      subset_tasks=ACTIVE + CANARIES, guard_canary_tasks=CANARIES, guard_enabled=True,
                      guard_canary_count=4, claim_active_failing_only=on)
    pipe._parent_ksample_scores = lambda t: (list(PARENT[t]), "x")
    return pipe


def test_claimed_are_failing_active_tasks_in_config_order_never_a_canary(tmp_path, monkeypatch) -> None:
    pipe = _pipe(tmp_path, monkeypatch)
    pipe.claimed_tasks = pipe._acquire_claimed_tasks()
    assert pipe.claimed_tasks == ["070", "072", "068"]          # 045 passed 5/5: fewer than 4, no 028 fill
    assert pipe._unclaimed_active() == ["045"]


def test_n_failure_tasks_caps_the_active_claims(tmp_path, monkeypatch) -> None:
    pipe = _pipe(tmp_path, monkeypatch, n=2)
    assert pipe._acquire_claimed_tasks() == ["070", "072"]


def test_all_canaries_pinned_and_unclaimed_active_tasks_stay_in_the_mini_eval(tmp_path, monkeypatch) -> None:
    pipe = _pipe(tmp_path, monkeypatch)
    pipe.claimed_tasks = pipe._acquire_claimed_tasks()
    monkeypatch.setenv("DARWINX_GATE_GUARD_COUNT", "4")
    panel = pipe._pick_guard_canaries(1)
    assert panel == CANARIES + ["045"]                           # 8 tasks with the 3 claimed
    assert sorted(pipe.claimed_tasks + panel) == sorted(ACTIVE + CANARIES)
    pipe.cfg.claim_active_failing_only = False
    assert pipe._pick_guard_canaries(1) == CANARIES              # off: the pinned panel alone


def test_without_a_pinned_panel_the_picker_output_is_unchanged(tmp_path, monkeypatch) -> None:
    """As in osworld-v2, R70 extends only the pinned panel; MAIN's picker output stays as is."""
    pipe = _pipe(tmp_path, monkeypatch)
    pipe.claimed_tasks = pipe._acquire_claimed_tasks()
    pipe.cfg.guard_canary_tasks = []
    pipe.passing_for_canary = list(CANARIES)
    pipe._guard_excluded_tasks = lambda: set()
    pipe._unreliable_guards = lambda: set()
    monkeypatch.setattr(pipeline.generalization, "pick_canary_tasks",
                        lambda **kw: list(kw["passing_tasks"])[:kw["k"]])
    assert pipe._unclaimed_active() == ["045"]
    assert pipe._pick_guard_canaries(1) == CANARIES


def test_the_gate_record_labels_an_unclaimed_active_task(tmp_path, monkeypatch) -> None:
    pipe = _pipe(tmp_path, monkeypatch)
    pipe.claimed_tasks = ["070", "072", "068"]
    written = {}
    pipe._write_stage = lambda name, text: written.__setitem__(name, text)
    pipe._parent_ksample_pass_rate = lambda t: (0.8, 0.8, "x")
    outcome = tm.outcome({"045": [1.0] * 5})
    outcome.mini_eval_job_dir = None
    pipeline.SelfEvolvePipeline._write_gate_report(pipe, 1, outcome, CANARIES + ["045"])
    assert "045 role=active-unclaimed" in written["iter_1_gate.txt"]
    assert "028 role=canary" in written["iter_1_gate.txt"]


def test_off_the_priority_tasks_only_order_the_shared_pool(tmp_path, monkeypatch) -> None:
    """Default (claim_active_failing_only=False): MAIN's pool.pick_and_claim, priority set or not."""
    pipe = _pipe(tmp_path, monkeypatch, on=False)
    calls = []
    monkeypatch.setattr(pipeline.pool, "pick_and_claim", lambda conn, **kw: calls.append(kw) or ["x"])
    assert pipe._acquire_claimed_tasks() == ["x"] and len(calls) == 1
    assert pipe._active_tasks() == [] and pipe._unclaimed_active() == []


def test_without_an_active_set_the_shared_pool_is_used(tmp_path, monkeypatch) -> None:
    pipe = _pipe(tmp_path, monkeypatch)
    monkeypatch.delenv("DARWINX_EVAL_PRIORITY_TASKS")
    calls = []
    monkeypatch.setattr(pipeline.pool, "pick_and_claim", lambda conn, **kw: calls.append(kw) or ["x"])
    assert pipe._acquire_claimed_tasks() == ["x"] and calls


def test_the_field_defaults_off() -> None:
    assert pipeline.PipelineConfig.__dataclass_fields__["claim_active_failing_only"].default is False
