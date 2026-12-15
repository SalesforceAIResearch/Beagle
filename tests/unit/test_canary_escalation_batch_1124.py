"""R58 (gate_basis: task_mean, canary_escalate_k): every tripped canary escalates as ONE batch, a
child-commit eval and a parent-commit eval (parent < 6 samples) started together. R63
(escalate_claimed): the deciding claimed tasks join the batch. R66 (rerun_allzero_parent_min): an
all-zero task on a strong parent is re-run once before the verdict."""
from __future__ import annotations

import json
import logging
import subprocess
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as s

PARENT = {"C1": [1.0] * 5, "C2": [1.0] * 5, "C3": [1.0] * 5, "075": [0.5] * 5}
EXTRA_CHILD = {"C1": [1.0] * 3, "C2": [0.0] * 3, "C3": [1.0] * 3}


def _run(tmp_path, monkeypatch, *, canaries, claimed=None, parent=None, extra_child=None, **kw):
    monkeypatch.setenv("DARWINX_GATE_REGRESSION_MARGIN", "0.20")
    kw.setdefault("canary_escalate_k", 3)
    return s.run_iteration(tmp_path, monkeypatch, claimed=claimed or {"075": [0.5] * 5},
                           canaries=canaries, parent={**PARENT, **(parent or {})},
                           extra_child={**EXTRA_CHILD, **(extra_child or {})}, **kw)


def test_two_tripped_canaries_are_one_batch_of_12_on_both_commits_concurrently(tmp_path, monkeypatch) -> None:
    out, _p, rec = _run(tmp_path, monkeypatch, canaries={"C1": [0.7] * 5, "C2": [0.7] * 5}, concurrent=True)
    calls = rec["calls"]
    assert sorted((side, tasks, k) for side, tasks, k, _ in calls) == [
        ("child", ["C1", "C2"], 3), ("parent", ["C1", "C2"], 3)]
    assert sum(len(tasks) * k for _s, tasks, k, _c in calls) == 12
    assert [c for side, _t, _k, c in calls if side == "parent"] == [tmp_path / "parent_pppppppp"]
    # C1 pooled (3.5 + 3) / 8 = 0.8125 vs parent (5 + 2.7) / 8 - 0.20 holds; C2 0.4375 trips.
    assert out.failed_canary_tasks == ["C2"] and rec["vetoed"] == ["C2"]


def test_the_batch_pools_node_and_drawn_samples(tmp_path) -> None:
    p = s.pipe(["075"], canary_escalate_k=3)
    p.worktree = SimpleNamespace(monet_dir=tmp_path, eval_dir=tmp_path)
    node_job = s.job(tmp_path / "node", {"C1": [0.7] * 5, "C2": [0.7] * 5})
    p._parent_eval_dir = lambda sha: __import__("contextlib").nullcontext(tmp_path)
    p._run_mini_eval = lambda tasks, *, iteration, _k_override=0, _job_suffix="", _cwd=None: SimpleNamespace(
        job_dir=s.job(tmp_path / ("sp" if _job_suffix.endswith("_parent") else "sc"),
                      {t: ([0.9] * _k_override if _job_suffix.endswith("_parent") else EXTRA_CHILD[t])
                       for t in tasks}))
    batch = p._escalate_tripped_canaries({"C1": PARENT["C1"], "C2": PARENT["C2"] * 2}, 1, node_job)
    assert batch["C1"] == ([1.0] * 5 + [0.9] * 3, [0.7] * 5 + [1.0] * 3)
    assert batch["C2"] == ([1.0] * 10, [0.7] * 5 + [0.0] * 3)          # parent >= 6: not redrawn


def test_one_tripped_canary_is_6_samples(tmp_path, monkeypatch) -> None:
    _out, _p, rec = _run(tmp_path, monkeypatch, canaries={"C1": [0.7] * 5, "C3": [1.0] * 5}, concurrent=True)
    assert sorted((side, tasks) for side, tasks, _k, _c in rec["calls"]) == [("child", ["C1"]), ("parent", ["C1"])]
    assert sum(len(tasks) * k for _s, tasks, k, _c in rec["calls"]) == 6


def test_an_unreachable_canary_is_left_out_of_the_batch(tmp_path, monkeypatch) -> None:
    out, _p, rec = _run(tmp_path, monkeypatch, canaries={"C1": [0.7] * 5, "C2": [0.0] * 5}, concurrent=True)
    assert sorted((side, tasks) for side, tasks, _k, _c in rec["calls"]) == [("child", ["C1"]), ("parent", ["C1"])]
    assert out.failed_canary_tasks == ["C2"]


def test_the_parent_eval_dir_is_a_detached_worktree_at_the_parent_and_is_removed(tmp_path) -> None:
    repo = tmp_path / "eval" / "monet_code"
    repo.mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                              check=True).stdout.strip()
    git("init", "-q")
    (repo / "f").write_text("parent\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "p")
    parent = git("rev-parse", "HEAD")
    (repo / "f").write_text("child\n")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "c")
    pipe = s.pipe([])
    pipe.worktree = SimpleNamespace(monet_dir=repo, eval_dir=tmp_path / "eval")
    with pipe._parent_eval_dir(parent) as box:
        assert (box / "monet_code" / "f").read_text() == "parent\n"
        assert (repo / "f").read_text() == "child\n"
        kept = box
    assert not kept.exists()
    assert len(git("worktree", "list").splitlines()) == 1


# --- R63: the claimed tasks that decide the verdict escalate in the same batch ------------------

def _claimed(tmp_path, monkeypatch, *, claimed, parent, extra, parent_extra, escalate_claimed=True):
    out, p, rec = _run(tmp_path, monkeypatch, canaries={"C3": [1.0] * 5}, claimed=claimed, parent=parent,
                       extra_child=extra, parent_extra=parent_extra, escalate_claimed=escalate_claimed)
    return rec["calls"], p, out


def test_a_claim_rose_task_is_escalated_and_loses_keep_on_merged_means(tmp_path, monkeypatch) -> None:
    # 075 0.80 vs 0.60 rose; +3 child at 0.40, +3 parent at 0.80 -> 0.65 vs 0.675: no_change.
    calls, p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.8] * 5}, parent={"075": [0.6] * 5},
                             extra={"075": [0.4] * 3}, parent_extra=0.8)
    assert sorted((side, tasks) for side, tasks, _k, _c in calls) == [("child", ["075"]), ("parent", ["075"])]
    assert out.escalation_raw["075"] == ([0.8] * 5, [0.6] * 5)
    assert p._claimed_mean_verdict(out, "skill") == "no_change" and out.reverted


def test_without_escalate_claimed_no_claimed_task_is_drawn(tmp_path, monkeypatch) -> None:
    calls, _p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.8] * 5}, parent={"075": [0.6] * 5},
                              extra={"075": [0.4] * 3}, parent_extra=0.8, escalate_claimed=False)
    assert calls == [] and not out.reverted                       # keep on the screen samples


def test_a_claim_rose_task_that_holds_on_merged_means_keeps(tmp_path, monkeypatch) -> None:
    _calls, p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.8] * 5}, parent={"075": [0.6] * 5},
                              extra={"075": [0.9] * 3}, parent_extra=0.6)
    assert p._claimed_mean_verdict(out, "skill") == "keep" and not out.reverted


def test_a_dropped_claimed_task_is_escalated_and_rejudged_on_merged_means(tmp_path, monkeypatch) -> None:
    calls, p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.8] * 5, "076": [0.5] * 5},
                             parent={"075": [0.6] * 5, "076": [0.6] * 5},
                             extra={"075": [0.9] * 3, "076": [0.7] * 3}, parent_extra=0.5)
    assert sorted((side, sorted(tasks)) for side, tasks, _k, _c in calls) == [
        ("child", ["075", "076"]), ("parent", ["075", "076"])]
    assert p._claimed_mean_verdict(out, "skill") == "keep"


def test_a_dropped_task_that_stays_down_on_merged_means_is_down(tmp_path, monkeypatch) -> None:
    _calls, p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.8] * 5, "076": [0.5] * 5},
                              parent={"075": [0.6] * 5, "076": [0.6] * 5},
                              extra={"075": [0.9] * 3, "076": [0.2] * 3}, parent_extra=0.6)
    assert p._claimed_mean_verdict(out, "skill") == "down"


def test_no_claim_rose_task_means_no_claimed_draw_and_a_note(tmp_path, monkeypatch) -> None:
    calls, _p, out = _claimed(tmp_path, monkeypatch, claimed={"075": [0.5] * 5}, parent={"075": [0.6] * 5},
                              extra={"075": [1.0] * 3}, parent_extra=0.6)
    assert calls == []
    assert out.escalation_notes["075"] == "escalation skipped: no claim_rose"


def test_the_gate_record_shows_raw_and_pooled(tmp_path, monkeypatch) -> None:
    _out, _p, rec = _run(tmp_path, monkeypatch, canaries={"C3": [1.0] * 5}, claimed={"075": [0.8] * 5},
                       parent={"075": [0.6] * 5}, extra_child={"075": [0.4] * 3}, parent_extra=0.8,
                       escalate_claimed=True)
    text = rec["written"]["iter_1_gate.txt"]
    assert "075 escalated: raw child mean 0.80 (0/5) parent mean 0.60 (0/5)" in text
    assert "075 role=claimed child mean 0.65 (0/8) parent mean 0.68 (0/8)" in text
    assert "source=pooled" in text


def test_pooled_parent_scores_do_not_leak_into_the_next_iteration(tmp_path) -> None:
    p = s.pipe(["075"])
    p._pooled_parent = {"075": [0.0] * 8}
    p._parent_ksample_scores = lambda task: ([0.5] * 5, "stored") if not p._pooled_parent else ([0.0] * 8, "stale")
    p._task_mean_failed_canaries(s.outcome({"075": [0.5] * 5}), [], 2)
    assert p._pooled_parent == {}


# --- R66: all-zero child on a strong-parent task is re-run once before the verdict -------------

def _r66(tmp_path, monkeypatch, *, c1, parent_c1=None, rerun=None, threshold=0.8):
    out, p, rec = _run(tmp_path, monkeypatch, canaries={"C1": c1}, parent={"C1": parent_c1 or [1.0] * 5},
                       rerun=rerun, canary_escalate_k=None, rerun_allzero_parent_min=threshold)
    return out, rec["reruns"], p


def test_an_all_zero_canary_on_a_parent_1_task_is_rerun_and_replaced(tmp_path, monkeypatch) -> None:
    out, reruns, p = _r66(tmp_path, monkeypatch, c1=[0.0] * 5, rerun={"C1": [1.0, 1.0, 1.0, 1.0, 0.0]})
    assert reruns == [(["C1"], 5)]
    assert out.scores_per_task["C1"] == [1.0, 1.0, 1.0, 1.0, 0.0] and out.failed_canary_tasks == []
    assert p._suspect_lines == [("suspected infra: C1 all-zero vs parent 1.00; errors: 0; "
                                 "re-run -> mean 0.80 (4/5)"), "  none found"]


def test_rerun_zeros_stand_and_the_verdict_uses_them(tmp_path, monkeypatch) -> None:
    out, reruns, p = _r66(tmp_path, monkeypatch, c1=[0.0] * 5)
    assert reruns == [(["C1"], 5)]
    assert out.scores_per_task["C1"] == [0.0] * 5 and out.failed_canary_tasks == ["C1"]
    assert p._suspect_lines[0].endswith("re-run -> mean 0.00 (0/5); zeros stand")


def test_one_nonzero_sample_or_a_weak_parent_or_no_flag_means_no_rerun(tmp_path, monkeypatch) -> None:
    assert _r66(tmp_path / "a", monkeypatch, c1=[0.0, 0.0, 0.3, 0.0, 0.0])[1] == []
    assert _r66(tmp_path / "b", monkeypatch, c1=[0.0] * 5, parent_c1=[0.6] * 5)[1] == []
    assert _r66(tmp_path / "c", monkeypatch, c1=[0.0] * 5, threshold=None)[1] == []


def test_infra_signals_come_from_the_classify_infra_hook(tmp_path) -> None:
    job = s.job(tmp_path / "job", {"068": [0.0, 0.0]})
    (job / "tasks" / "068__s0" / "infra.json").write_text(json.dumps({"kind": "proxy-502"}))
    pipe = s.pipe(["068"], rerun_allzero_parent_min=0.8)
    pipe._run_mini_eval = lambda tasks, **kw: SimpleNamespace(job_dir=s.job(tmp_path / "rr", {"068": [1.0, 0.0]}))
    replaced, lines = pipe._rerun_suspected_infra(job, ["068"], parent_mean_of=lambda t: 0.8, iteration=1,
                                                  suffix="_rerun_infra")
    assert sorted(replaced["068"]) == [0.0, 1.0]
    assert lines == ["suspected infra: 068 all-zero vs parent 0.80; errors: 1; re-run -> mean 0.50 (1/2)",
                     "  068__s0 proxy-502"]


def test_a_raising_scan_leaves_the_zeros_standing(tmp_path, monkeypatch, caplog) -> None:
    out, _p, _rec = _run(tmp_path, monkeypatch, canaries={"C1": [0.0] * 5}, parent={"C1": [1.0] * 5},
                         canary_escalate_k=None, rerun_allzero_parent_min=0.8)
    assert out.failed_canary_tasks == ["C1"]                    # baseline: zeros stand after re-run
    p2 = s.pipe(["C1"], rerun_allzero_parent_min=0.8)
    p2._rerun_suspected_infra = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad layout"))
    p2._parent_ksample_scores = lambda task: ([1.0] * 5, "stored")
    o = s.outcome({"C1": [0.0] * 5})
    with caplog.at_level(logging.WARNING):
        assert p2._task_mean_failed_canaries(o, ["C1"], 1) == ["C1"]
    assert "suspected-infra check failed: bad layout" in caplog.text


def test_the_final_eval_uses_the_rerun_samples(tmp_path) -> None:
    job = s.job(tmp_path / "final", {"043": [0.0, 0.0, 0.0], "069": [0.5, 0.5, 0.5]})
    pipe = s.pipe(["043", "069"], rerun_allzero_parent_min=0.8)
    written = {}
    pipe._write_stage = lambda name, text: written.__setitem__(name, text)
    pipe._parent_ksample_scores = lambda t: ([1.0] * 3, "x")
    pipe._run_mini_eval = lambda tasks, **kw: SimpleNamespace(job_dir=s.job(tmp_path / "rr", {"043": [1.0, 1.0, 0.0]}))
    final = SimpleNamespace(job_dir=job, task_names=["043", "069"])
    pipe._final_suspected_infra(final, None)
    assert pipe._final_child_means(final)["043"] == pytest.approx(2 / 3)
    assert pipe._final_child_means(final)["069"] == pytest.approx(0.5)
    assert written["final_suspected_infra.txt"].startswith("suspected infra: 043 all-zero vs parent 1.00")


def test_default_settings_never_reach_the_task_mean_canary_loop(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(s.pipeline.SelfEvolvePipeline, "_task_mean_failed_canaries",
                        lambda *a, **k: pytest.fail("legacy gate reached the task_mean loop"))
    out, _p, rec = _run(tmp_path, monkeypatch, canaries={"C1": [0.7] * 5}, gate_basis="legacy",
                        canary_escalate_k=None)
    assert rec["calls"] == [] and "iter_1_gate.txt" not in rec["written"]
    assert out.failed_canary_tasks == ["C1"]                    # MAIN: reward 0.0 < 1.0


def test_infra_signals_look_only_at_sample_dirs_one_or_two_deep(tmp_path) -> None:
    job = s.job(tmp_path / "job", {"068": [0.0, 0.0]})
    (job / "tasks" / "068__s0" / "infra.json").write_text(json.dumps({"kind": "proxy-502"}))
    top = job / "068__top"                                             # job/<sample>
    top.mkdir()
    (top / "infra.json").write_text(json.dumps({"kind": "vm-boot"}))
    nested = job / "tasks" / "068__s1" / "agent" / "068__deep"          # inside a sample's agent/
    nested.mkdir(parents=True)
    (nested / "infra.json").write_text(json.dumps({"kind": "deep"}))
    deeper = job / "a" / "b" / "068__s9"                               # depth 3
    deeper.mkdir(parents=True)
    (deeper / "infra.json").write_text(json.dumps({"kind": "deep"}))
    pipe = s.pipe(["068"])
    assert pipe._infra_signals(job, ["068"]) == {"068": ["068__top vm-boot", "068__s0 proxy-502"]}
    assert sorted(pipe.hooks.classified) == ["068__s0", "068__s1", "068__top"]
