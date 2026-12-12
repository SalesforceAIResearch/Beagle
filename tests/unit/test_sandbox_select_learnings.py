"""``proposer_sandbox`` routes the select (``_invoke_picker_agent``) and learnings
(``_write_learnings``) stages through ``_run_proposer``, as osworld-v2 did. With the flag off both
call ``meta_agent.run`` exactly as MAIN does. Neither call site is reachable from a golden seam
(``_phase4_pick_best_commit`` runs outside ``finalize`` / ``run_iteration``, and MAIN has no caller
of ``_open_pr_and_summarize``), so each is pinned here, flag off and on."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.golden import harness
from tests.unit import sandbox_support  # noqa: F401 — puts ``evolve`` on the import path

SHA_A, SHA_B = "a" * 40, "b" * 40
PICK = f"<<<SELECTED_COMMIT>>>\n{SHA_B}\n<<<END>>>"


def _pipe(tmp_path: Path, monkeypatch, *, sandbox: bool):
    m = harness.modules()
    p = harness._pipeline(m, {"parent": {"id": "par", "commit_sha": SHA_A}, "claimed_tasks": ["t1"],
                              "proposer_sandbox": sandbox, "picker_timeout_s": 77,
                              "meta_model": "fx-model", "meta_effort": "fx-effort"}, tmp_path)
    p._save_prompt = lambda *a, **k: None
    p.iterations = []
    p.child_node = SimpleNamespace(id="child", score=0.5, effort_md_path=None)
    p.parent_node.score = 0.25
    p.cfg.reports_root = tmp_path / "reports"
    p.cfg.campaign = "fx-camp"
    p.cfg.picker_timeout_s = 77           # a PipelineConfig property, not a field
    meta_calls, proposer_calls = [], []

    def meta_run(prompt, **kw):
        meta_calls.append((prompt, kw))
        return SimpleNamespace(error=None, text=PICK)

    monkeypatch.setattr(m.pl.meta_agent, "run", meta_run)

    def run_proposer(i, stage, prompt, **kw):
        proposer_calls.append((i, stage, prompt, kw))
        return p._proposer_reply

    p._proposer_reply = (SimpleNamespace(error=None, text=PICK), None)
    p._run_proposer = run_proposer
    return p, m, meta_calls, proposer_calls


CANDIDATES = [{"full_sha": SHA_B, "short_sha": SHA_B[:7], "iteration": 1, "commits": [SHA_B],
               "claimed_rewards": {"t1": 1.0}, "claimed_wins": 1, "claimed_total": 1,
               "canary_tasks": [], "failed_canary_tasks": [], "canary_passed": 0,
               "canary_failures": 0, "canary_total": 0, "canary_failure_rate": 0.0,
               "mini_eval_net_gain": 1, "complexity": "n/a", "efficiency": "",
               "mini_eval_job_dir": None, "claimed_pass_rates": {}, "claimed_progress": 0.0}]


def _pick(p):
    try:
        return p._invoke_picker_agent(CANDIDATES)
    finally:
        p.conn.close()


def test_select_flag_off_calls_meta_agent_as_main(tmp_path, monkeypatch) -> None:
    p, _m, meta_calls, proposer_calls = _pipe(tmp_path, monkeypatch, sandbox=False)
    assert _pick(p) == SHA_B
    assert proposer_calls == []
    (_prompt, kw), = meta_calls
    assert kw == {"workspace": p.worktree.eval_dir, "log_path": p.cursor_log_dir / "select.log",
                  "model": "fx-model", "plan_mode": True, "timeout_s": 77,
                  "reasoning_effort": "fx-effort"}


def test_select_flag_on_runs_in_the_sandbox(tmp_path, monkeypatch) -> None:
    p, _m, meta_calls, proposer_calls = _pipe(tmp_path, monkeypatch, sandbox=True)
    assert _pick(p) == SHA_B
    assert meta_calls == []
    (i, stage, _prompt, kw), = proposer_calls
    assert (i, stage, kw) == (0, "select", {"plan_mode": True, "timeout_s": 77, "log_name": "select.log"})


def test_select_breach_yields_no_pick(tmp_path, monkeypatch) -> None:
    p, _m, _meta, _prop = _pipe(tmp_path, monkeypatch, sandbox=True)
    p._proposer_reply = (None, "deny")
    assert _pick(p) is None


def _learn(p, tmp_path):
    harness.modules().tree.node_dir(p.cfg.reports_root, p.cfg.campaign, p.child_node.id).mkdir(
        parents=True, exist_ok=True)
    try:
        p._write_learnings("https://example.invalid/pr/1")
    finally:
        p.conn.close()
    return tmp_path / "reports"


def _learnings_files(root: Path) -> list[Path]:
    return sorted(root.rglob("learnings.md")) if root.exists() else []


def test_learnings_flag_off_calls_meta_agent_as_main(tmp_path, monkeypatch) -> None:
    p, _m, meta_calls, proposer_calls = _pipe(tmp_path, monkeypatch, sandbox=False)
    root = _learn(p, tmp_path)
    assert proposer_calls == []
    (_prompt, kw), = meta_calls
    assert kw == {"workspace": p.worktree.eval_dir, "log_path": p.cursor_log_dir / "learnings.log",
                  "model": "fx-model", "plan_mode": True, "timeout_s": 77,
                  "reasoning_effort": "fx-effort"}
    assert [f.read_text() for f in _learnings_files(root)] == [PICK]


@pytest.mark.parametrize("breach", [None, "deny"])
def test_learnings_flag_on_runs_in_the_sandbox(tmp_path, monkeypatch, breach) -> None:
    p, _m, meta_calls, proposer_calls = _pipe(tmp_path, monkeypatch, sandbox=True)
    if breach:
        p._proposer_reply = (None, breach)
    root = _learn(p, tmp_path)
    assert meta_calls == []
    (i, stage, _prompt, kw), = proposer_calls
    assert (i, stage, kw) == (0, "learnings", {"plan_mode": True, "timeout_s": 77,
                                               "log_name": "learnings.log"})
    assert len(_learnings_files(root)) == (0 if breach else 1)
