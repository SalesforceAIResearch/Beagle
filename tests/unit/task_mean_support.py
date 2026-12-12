"""Shared drivers for the gate_basis=task_mean tests (ported from the osworld-v2 gate tests).

* :class:`FakeHooks`: an EvolveHooks whose ``sample_scores`` reads ``<job>/tasks/<task>__s<n>/
  result.txt`` and whose ``classify_infra`` reads ``infra.json``, standing in for a benchmark
  plugin that keeps one score file per sample.
* :func:`job`: writes such a job dir.
* :func:`pipe`: a bare ``SelfEvolvePipeline`` (no ``__init__``) with PipelineConfig's declared
  defaults, ``gate_basis="task_mean"`` and the FakeHooks.
* :func:`run_iteration`: ``_run_iteration`` driven with the golden harness's stubs (proposer,
  git, DB writes, archiving) plus the mini-eval job and the parent samples given per test.
* :func:`finalize`: ``_finalize`` on a fixed avg@k panel, with the eval and the tree writes
  stubbed, returning what it would store.
* lineage helpers (commit 3): :func:`git`, :func:`skill_repo`, :func:`commit` and
  :func:`lineage_pipe` -- an evolvee git repo whose skills live under ``memory/`` and a bare
  pipeline on it with the lineage fields given per test.
"""
from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from beagle.algorithms.darwinx._launch import prepare_import_path
from beagle.benchmarks.base import EvolveHooks
from tests.golden import harness

prepare_import_path()
from evolve import pipeline

LOG = logging.getLogger("task-mean-test")


class FakeHooks(EvolveHooks):
    """A benchmark that writes ``tasks/<task>__s<n>/result.txt`` per sample."""

    def __init__(self) -> None:
        self.classified: list[str] = []

    def sample_scores(self, job_dir):
        root = Path(job_dir)
        out: dict[str, list[float]] = {}
        if not root.is_dir():
            return out
        for path in sorted(root.rglob("result.txt")):
            if "/tasks/" not in path.as_posix():
                continue
            try:
                value = float(path.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                continue
            out.setdefault(path.parent.name.split("__s", 1)[0], []).append(value)
        return out

    def classify_infra(self, sample_dir):
        self.classified.append(Path(sample_dir).name)
        marker = Path(sample_dir) / "infra.json"
        if marker.is_file():
            return json.loads(marker.read_text()).get("kind", "infra")
        return None

    def base_task_id(self, task_id):
        """``073__s4`` -> ``073`` (one score file per sample, named ``<task>__s<n>``)."""
        return str(task_id).split("__s", 1)[0]


def job(root: Path, scores: dict[str, list[float]]) -> Path:
    for task, values in scores.items():
        for n, value in enumerate(values):
            d = Path(root) / "tasks" / f"{task}__s{n}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.txt").write_text(f"{value}\n")
    Path(root).mkdir(parents=True, exist_ok=True)
    return Path(root)


def cfg(**overrides) -> SimpleNamespace:
    """PipelineConfig's declared defaults (as the golden harness builds them), task_mean on."""
    values = {**harness.declared_defaults(pipeline), **harness._UNDECLARED, "gate_basis": "task_mean"}
    values.update(overrides)
    return SimpleNamespace(**values)


def pipe(claimed=(), *, parent_job: Path | None = None, **cfg_overrides):
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = LOG
    p.conn = sqlite3.connect(":memory:")
    p.cfg = cfg(**cfg_overrides)
    p._hooks = FakeHooks()
    p.claimed_tasks = list(claimed)
    p.pipeline_id = "p1"
    p.parent_node = SimpleNamespace(id="parentnode", commit_sha="p" * 40, parent_id=None,
                                    job_log_path=str(parent_job) if parent_job else None)
    return p


def outcome(scores: dict[str, list[float]], *, canary: bool = True):
    from beagle.algorithms.darwinx.vendor.evolve import gate_units as gu
    return pipeline.IterationOutcome(
        iteration=1, canary_passed=canary, failed_canary_tasks=[] if canary else ["C1"],
        pass_rates_per_task={t: gu.pass_and_partial(v)[0] for t, v in scores.items()},
        partial_means_per_task={t: gu.pass_and_partial(v)[1] for t, v in scores.items()},
        scores_per_task={t: list(v) for t, v in scores.items()},
    )


# ── _run_iteration ────────────────────────────────────────────────────────────

CODE_DIFF = ("diff --git a/src/agent.py b/src/agent.py\n--- a/src/agent.py\n+++ b/src/agent.py\n"
             "@@ -1,2 +1,3 @@\n import os\n+RETRIES = 2\n def run():\n")


def run_iteration(tmp_path: Path, monkeypatch, *, claimed: dict[str, list[float]],
                  canaries: dict[str, list[float]], parent: dict[str, list[float]],
                  extra_child: dict[str, list[float]] | None = None, parent_extra: float = 0.9,
                  rerun: dict[str, list[float]] | None = None, concurrent: bool = False,
                  **cfg_overrides):
    """One iteration whose mini-eval drew ``claimed`` + ``canaries``; returns (outcome, pipe, rec).

    ``parent``: the parent's stored k samples per task (``_parent_ksample_scores``; pooled
    escalation resamples take over once drawn). Extra draws (``_run_mini_eval``) give
    ``extra_child[task]`` on the child side, ``parent_extra`` x k on the parent side, and
    ``rerun[task]`` (default zeros) for an R66 re-run.
    """
    import threading
    extra_child = dict(extra_child or {})
    rec: dict = {"calls": [], "reruns": [], "vetoed": None, "written": {}}
    barrier = threading.Barrier(2, timeout=5)
    mini_scores = {**claimed, **canaries}
    mini = job(tmp_path / "mini", mini_scores)
    inp = {"pipeline_kind": "evolve", "guard_enabled": True, "pipeline_id": "fx-pid",
           "claimed_tasks": list(claimed), "passing_for_canary": list(canaries),
           "parent": {"id": "parentnode", "commit_sha": "p" * 40}}
    m = harness.modules()
    p = harness._pipeline(m, inp, tmp_path)
    p.cfg = cfg(**{**{k: getattr(p.cfg, k) for k in vars(p.cfg)}, "gate_basis": "task_mean",
                   **cfg_overrides})
    p._hooks = FakeHooks()
    p.parent_node.parent_id = None

    def mini_eval(tasks, *, iteration, _k_override=None, _job_suffix="", _cwd=None):
        if "_rerun_infra" in _job_suffix:
            rec["reruns"].append((list(tasks), _k_override))
            return SimpleNamespace(job_dir=job(tmp_path / "job_rerun", {
                t: list((rerun or {}).get(t) or [0.0] * _k_override) for t in tasks}))
        side = "parent" if _job_suffix.endswith("_parent") else "child"
        rec["calls"].append((side, list(tasks), _k_override, _cwd))
        if concurrent:
            barrier.wait()
        scores = {t: ([parent_extra] * _k_override if side == "parent" else list(extra_child[t]))
                  for t in tasks}
        return SimpleNamespace(job_dir=job(tmp_path / f"job_{side}", scores))

    screened = SimpleNamespace(
        job_dir=mini, score=0.5, n_trials=10, n_errors=0,
        task_rewards={t: 0.0 for t in mini_scores}, task_pass_rates={t: 0.0 for t in mini_scores})

    def parent_scores(task):
        pooled = (p.__dict__.get("_pooled_parent") or {}).get(task)
        if pooled:
            return list(pooled), "pooled"
        return (list(parent[task]), "parentno:stored") if task in parent else ([], "")

    def veto(failed):
        rec["vetoed"] = list(failed)

    patch = harness.Patcher()
    try:
        patch.set(pipeline.worktree, "head_sha", lambda *a, **k: "pre")
        patch.set(pipeline.worktree, "commits_since", lambda *a, **k: ["c1"])
        patch.set(pipeline.worktree, "diff_against", lambda *a, **k: CODE_DIFF)
        patch.set(pipeline.worktree, "reset_to", lambda *a, **k: None)
        patch.set(pipeline.meta_agent, "run",
                  lambda *a, **k: SimpleNamespace(error=None, text="## Plan\n\n" + "step " * 80))
        patch.set(pipeline.tree, "append_commits", lambda *a, **k: None)
        patch.set(pipeline.tree, "get_node", lambda conn, node_id: p.child_node)
        for name, value in {
            "_render_analyze_prompt": lambda *a, **k: "fx", "_render_implement_prompt": lambda *a, **k: "fx",
            "_render_review_prompt": lambda *a, **k: "fx", "_save_prompt": lambda *a, **k: None,
            "_effort_append": lambda *a, **k: None, "_persist_iteration_outcome": lambda *a, **k: None,
            "_iteration_input_logs": lambda i: Path("/fx/job-missing"),
            "_read_test_outputs": lambda *a, **k: None,
            "_archive_mini_eval_result": lambda job_dir, i: job_dir,
            "_heartbeat_during_eval": lambda label: contextlib.nullcontext(),
            "_run_mini_eval_screened": lambda tasks, *, iteration: screened,
            "_pick_guard_canaries": lambda i, diff=None: list(canaries),
            "_parent_ksample_scores": parent_scores, "_run_mini_eval": mini_eval,
            "_parent_eval_dir": lambda sha: contextlib.nullcontext(tmp_path / f"parent_{sha[:8]}"),
            "_record_guard_veto": veto,
            "_write_stage": lambda name, body: rec["written"].__setitem__(name, body),
        }.items():
            patch.set(p, name, value)
        out = p._run_iteration(1)
    finally:
        patch.undo()
    return out, p, rec


# ── _finalize ─────────────────────────────────────────────────────────────────

K = 5


def result(rates: dict[str, float], job_dir: Path, *, counts_k: int | None = None,
           scores: dict[str, list[float]] | None = None):
    """An avg@k EvalResult built by the eval runner's own row parser; ``counts_k`` adds
    ``passes``/``n_samples`` per row; ``scores`` writes the per-sample result.txt files."""
    if scores:
        job(job_dir, scores)
    rows = []
    for t, r in rates.items():
        row = {"task_id": t, "reward": r, "resolved": r >= 1.0}
        if counts_k:
            row.update(passes=round(r * counts_k), n_samples=counts_k)
        rows.append(row)
    raw = {"per_task_results": rows, "errors": [],
           "totals": {"num_tasks": len(rows), "num_tasks_resolved": sum(r["resolved"] for r in rows),
                      "num_tasks_errored": 0},
           "_avg_at_k": 3 if counts_k else K}
    Path(job_dir).mkdir(parents=True, exist_ok=True)
    return pipeline.eval_runner._build_eval_result(
        raw, job_dir, subset=f"full@avg{3 if counts_k else K}", task_names=list(rates))


def finalize(tmp_path: Path, monkeypatch, *, child: dict[str, float], parent: dict[str, float],
             mini: dict[str, float], claimed=("X", "Y"), parent_score: float = 0.5,
             child_scores: dict[str, list[float]] | None = None, counts_k: int | None = None,
             **cfg_overrides) -> dict:
    """``_finalize`` on a fixed avg@k panel (confirm-before-parent), task_mean + claimed keep."""
    for name, value in {
        "DARWINX_GATE_DEFER_NODE_FULL_EVAL": "1", "DARWINX_GATE_FIXED_EVAL_PANEL": "1",
        "DARWINX_GATE_CONFIRM_BEFORE_PARENT": "1", "DARWINX_GATE_CONFIRM_K_SAMPLES": str(K),
        "DARWINX_GATE_REQUIRE_EXTENSION": "0", "DARWINX_GATE_QD_ARCHIVE": "0",
        "DARWINX_GATE_ARCHIVE_ALL": "0", "DARWINX_GATE_EVAL_PANEL_SIZE": "0",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DARWINX_EVAL_FULLSET_TASKS", raising=False)
    final = result(child, tmp_path / "job", counts_k=counts_k, scores=child_scores)
    monkeypatch.setattr(pipeline.eval_runner, "run_full_avg_k", lambda **kw: final)

    store: dict = {"update_node": []}
    monkeypatch.setattr(pipeline.tree, "update_pipeline", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.tree, "heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.tree, "update_node",
                        lambda conn, nid, **kw: store["update_node"].append(kw))
    monkeypatch.setattr(pipeline.tree, "get_node", lambda conn, nid: p.child_node)
    monkeypatch.setattr(pipeline.worktree, "head_sha", lambda d: "c" * 40)
    monkeypatch.setattr(pipeline.worktree, "reset_to", lambda d, sha: None)

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE iteration_outcomes (pipeline_id TEXT, claimed_rewards_json TEXT)")
    conn.execute("INSERT INTO iteration_outcomes VALUES (?, ?)", ("p1", json.dumps(mini)))
    parent_solved = [t for t, r in parent.items() if r >= 1.0]
    parent_failed = [t for t, r in parent.items() if r < 1.0]
    parent_eval = SimpleNamespace(
        task_rewards=dict(parent), solved_tasks=parent_solved, failed_tasks=parent_failed,
        unsolved_tasks=parent_failed, partially_solved_tasks=[], score=parent_score,
        improved_tasks=[], regressed_tasks=[], job_log_path=None, subset_label="full@avg5",
        metadata_json="{}")

    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = LOG
    p.conn = conn
    p._hooks = FakeHooks()
    p.pipeline_id = "p1"
    p.claimed_tasks = list(claimed)
    p.iterations = []
    p.worktree = SimpleNamespace(monet_dir=str(tmp_path), eval_dir=tmp_path)
    p.child_node = SimpleNamespace(id="child", commits=["c" * 40], picked_commit_sha=None)
    p.parent_node = SimpleNamespace(
        id="parent", commit_sha="p" * 40, score=parent_score, subset="full", job_log_path=None,
        solved_tasks=parent_solved, failed_tasks=parent_failed, unsolved_tasks=parent_failed,
        partially_solved_tasks=[], improved_tasks=[], regressed_tasks=[], parent_id=None)
    p.cfg = cfg(**{"campaign": "camp", "adaptive_subset_enabled": False, "subset_label": "full",
                   "subset_tasks": list(child), "pipeline_kind": "evolve",
                   "config_path": tmp_path / "c.yaml", "auto_report": False,
                   "final_keep_rule": "claimed", **cfg_overrides})
    p._search_eval = lambda node=None: parent_eval
    p._run_pre_final_equivalence_gate = lambda: None
    p._heartbeat_during_eval = lambda label: contextlib.nullcontext()
    p._archive_final_eval_job_if_small = lambda d: d
    p._subtractive = lambda: False

    def persist(**kw):
        store["persisted"] = kw
        score = kw["result"].score
        return SimpleNamespace(score=score, improved_tasks=[], regressed_tasks=[])

    p._persist_node_eval_result = persist
    p._mark_done = lambda status: store.setdefault("status", status)
    for name in ("_push_child_branch", "_record_experiences_from_eval"):
        setattr(p, name, lambda *a, **k: None)

    assert p._finalize() == 0
    stored = [kw for kw in store["update_node"] if "improved_tasks_json" in kw][-1]
    return {
        "final": final, "pipe": p,
        "improved": stored["improved_tasks_json"], "regressed": stored["regressed_tasks_json"],
        "solved": stored["solved_tasks_json"], "score": stored.get("score"),
        "persisted": store["persisted"], "status": store["status"],
        "update_node_calls": list(store["update_node"]),
    }


# ── lineage (SEEN/HELDOUT, lineage history, repair) ───────────────────────────

def git(repo: Path, *args: str) -> str:
    import os
    import subprocess
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


def skill_repo(tmp_path: Path, files: dict[str, str] | None = None, *, name: str = "monet") -> tuple[Path, str]:
    """An evolvee repo with ``memory/chrome/SKILL.md`` plus ``files``, one commit; (repo, sha)."""
    repo = Path(tmp_path) / name
    (repo / "memory" / "chrome").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "memory" / "chrome" / "SKILL.md").write_text("# chrome\n")
    for rel, body in (files or {}).items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(body)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "parent")
    return repo, git(repo, "rev-parse", "HEAD")


def commit(repo: Path, rel: str = "memory/chrome/SKILL.md", body: str = "# chrome\n- step\n") -> str:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(body)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "proposer")
    return git(repo, "rev-parse", "HEAD")


def lineage_pipe(repo: Path | None, *, claimed=("072",), skill_root: str = "memory", **cfg_overrides):
    """A bare pipeline on ``repo`` (PipelineConfig defaults, legacy gate) with FakeHooks, the
    skill root ``memory`` and ``cfg_overrides`` (e.g. ``lineage_history=True``)."""
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = LOG
    p.conn = sqlite3.connect(":memory:")
    p.cfg = cfg(**{"gate_basis": "legacy", **cfg_overrides})
    p._hooks = FakeHooks()
    p._skill_root = lambda: skill_root
    p.worktree = SimpleNamespace(monet_dir=str(repo)) if repo is not None else None
    p.child_node = SimpleNamespace(id="n1")
    p.parent_node = SimpleNamespace(id="4092beac", commit_sha=None, parent_id=None)
    p.pipeline_id = "p1"
    p.claimed_tasks = list(claimed)
    p._failing_pieces, p._skill_teacher_files, p._skill_teacher_tasks = [], [], []
    return p
