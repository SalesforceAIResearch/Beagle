"""Parent top-up (gate_basis: task_mean): before claiming, draw k samples on the parent commit
for every priority task and pinned canary whose parent k-rate is missing, store the job on the
parent node, and make a measured, unsolved priority task claimable on the parent.

Ported from osworld-v2 (``_ensure_parent_topup`` / ``_topup_targets`` / ``_record_parent_failures``;
osworld-v2 had no unit test for them). The priority tasks come from ``pool._priority_substrings``;
the parent commit is evaluated in ``_parent_eval_dir``'s throwaway worktree. Legacy: never runs."""
from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import tree

PRIORITY = ["070", "072", "045"]
CANARIES = ["028", "030"]
K = 3


def _pipe(tmp_path, monkeypatch, draws: dict[str, list[float]] | None = None, **cfg):
    monkeypatch.setenv("DARWINX_EVAL_PRIORITY_TASKS", "070,072,045")
    conn = tree.connect(tree.db_path_for(tmp_path / "camp", "camp"))
    tree.insert_node(conn, id="base", campaign="camp", branch_name="b", commit_sha="a" * 40,
                     parent_id=None, subset="s", status="completed", pipeline_id="p0")
    tree.upsert_node_eval(conn, campaign="camp", node_id="base", eval_kind="subset_final",
                          subset_label="s", task_names=PRIORITY + CANARIES + ["099"],
                          solved_tasks=PRIORITY + CANARIES, unsolved_tasks=["099"])
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.conn, p.pipeline_id, p.log = conn, "p1", logging.getLogger("topup")
    p.parent_node = tree.get_node(conn, "base")
    p._hooks = tm.FakeHooks()
    p.cfg = tm.cfg(campaign="camp", subset_label="s", mini_eval_k_samples=K,
                   subset_tasks=PRIORITY + CANARIES + ["099"], guard_canary_tasks=CANARIES, **cfg)
    rec: dict = {"calls": [], "boxes": []}

    @contextlib.contextmanager
    def parent_eval_dir(sha):
        rec["boxes"].append(sha)
        yield tmp_path / "box"

    def mini_eval(tasks, *, iteration, _k_override=None, _job_suffix="", _cwd=None):
        rec["calls"].append((list(tasks), iteration, _k_override, _job_suffix, _cwd))
        job = tm.job(tmp_path / f"topup_{len(rec['calls'])}", {t: (draws or {})[t] for t in tasks})
        return SimpleNamespace(job_dir=job, n_errors=0)

    p._parent_eval_dir = parent_eval_dir
    p._run_mini_eval = mini_eval
    return p, rec


def _search_eval(p):
    return tree.node_search_eval(p.conn, campaign="camp", node_id="base")


def test_targets_are_the_priority_tasks_then_the_pinned_canaries(tmp_path, monkeypatch) -> None:
    p, _rec = _pipe(tmp_path, monkeypatch)
    assert p._topup_targets() == PRIORITY + CANARIES


def test_missing_parent_rates_are_drawn_on_the_parent_commit_and_stored(tmp_path, monkeypatch) -> None:
    draws = {"070": [0.0] * K, "072": [1.0, 0.0, 1.0], "045": [1.0] * K, "028": [0.0] * K,
             "030": [1.0] * K}
    p, rec = _pipe(tmp_path, monkeypatch, draws)
    p._ensure_parent_topup()
    assert rec["boxes"] == ["a" * 40]
    assert rec["calls"] == [(PRIORITY + CANARIES, 0, K, "_parent_topup", tmp_path / "box")]
    stored = tree.latest_node_eval(p.conn, campaign="camp", node_id="base", eval_kind="mini_eval")
    assert stored.metadata["basis"] == "parent_topup" and stored.metadata["k"] == K
    assert stored.task_rewards["072"] == pytest.approx(2 / 3)
    # The stored job is where the parent k-rate now comes from.
    assert p._parent_sample_counts("072") == (2, 3)
    # A measured, unsolved priority task becomes claimable; a canary never does.
    ev = _search_eval(p)
    assert "070" in ev.unsolved_tasks and "072" in ev.partially_solved_tasks
    assert "028" not in ev.unsolved_tasks and "045" not in ev.unsolved_tasks + ev.partially_solved_tasks


def test_stored_parent_rates_draw_nothing(tmp_path, monkeypatch) -> None:
    p, rec = _pipe(tmp_path, monkeypatch)
    stored = {"070": [0.0, 0.0, 1.0], "072": [1.0] * 5, "045": [1.0] * 5, "028": [1.0] * 5, "030": [1.0] * 5}
    p._parent_ksample_scores = lambda t: (list(stored[t]), "x")
    p._ensure_parent_topup()
    assert rec["calls"] == []
    assert "070" in _search_eval(p).partially_solved_tasks


def test_a_short_draw_is_an_error_not_a_rate(tmp_path, monkeypatch) -> None:
    p, _rec = _pipe(tmp_path, monkeypatch, {t: [1.0] for t in PRIORITY + CANARIES})
    with pytest.raises(RuntimeError, match="parent top-up: 070 has 1 samples"):
        p._ensure_parent_topup()


@pytest.mark.parametrize("basis,ran", [("legacy", False), ("task_mean", True)])
def test_phase3_tops_up_only_under_task_mean(tmp_path, monkeypatch, basis, ran) -> None:
    p, _rec = _pipe(tmp_path, monkeypatch, gate_basis=basis)
    calls = []
    p._ensure_parent_topup = lambda: calls.append(1)
    p._acquire_claimed_tasks = list
    p.child_node = SimpleNamespace(id="child")
    p.worktree = SimpleNamespace(monet_dir=str(tmp_path), eval_dir=str(tmp_path))
    monkeypatch.setattr(pipeline.tree, "update_pipeline", lambda *a, **k: None)
    p._phase3_loop()
    assert bool(calls) is ran
