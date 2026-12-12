"""R61 (core half): recompute a finished iteration's task_mean gate from the samples that count.

A benchmark may decide after the fact that some samples hit infra (OSWorld-V2: a grading-time
cookie failure, voided by the plugin). Its ``EvolveHooks.sample_scores`` then reports them with
``void`` set (``samples=True``) or not at all. This module rebuilds the gate rows of one node's
iteration from what remains and judges them again:

* child side: the iteration's mini-eval job plus the extra child jobs the gate record names
  (``job child <dir>``: R58 escalation, R66 re-run);
* parent side: the nearest ancestor's k samples plus the parent resample jobs the gate record
  names (``job parent <dir>``);
* :func:`judge`: a task with fewer than ``k`` valid child samples is "insufficient, no
  verdict"; a canary holds at child mean >= parent mean - margin; claimed tasks go through
  ``gate_units.claimed_verdict``.

:func:`recompute_gate` returns the record ``iter_<i>_gate.recomputed.txt`` (beside the original
``iter_<i>_gate.txt``, which stays) and :func:`write_record` writes it. state.db is never written.
``lineage_history.recomputed_gate`` reads :func:`recompute_rows` and prefers that record's
verdict line. Nothing in the pipeline calls :func:`recompute_gate`; the benchmark's tooling does
(the classifier and the voiding stay with the benchmark).
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from . import gate_units as gu
from . import lineage_history as lh

RECORD_NAME = "iter_{i}_gate.recomputed.txt"


def judge(rows: list[tuple[str, str, list[float], list[float], int]], *, k: int, margin: float,
          tol_of: Callable) -> tuple[list[str], str]:
    """(lines, verdict) for (task, role, child scores, parent scores, voided count) rows.

    A task with fewer than ``k`` valid child samples is "insufficient, no verdict". Canary:
    holds when child mean >= parent mean - margin. Claimed: claimed_verdict per task."""
    lines, failed, child_means, parent_means, tol = [], [], {}, {}, {}
    for task, role, child, parent, voided in rows:
        void = f", infra-voided {voided}" if voided else ""
        head = f"{task} role={role} child {gu.format_mean(child)} parent {gu.format_mean(parent)}"
        if len(child) < k or not parent:
            lines.append(f"{head} -> insufficient ({len(child)} valid{void}), no verdict")
            continue
        c, p = gu.pass_and_partial(child)[1], gu.pass_and_partial(parent)[1]
        if role == "canary":
            holds = gu.canary_holds(c, p, margin)
            lines.append(f"{head} floor={p - margin:.3f} -> {'holds' if holds else 'DOWN'}{void}")
            if not holds:
                failed.append(task)
        else:
            child_means[task], parent_means[task], tol[task] = c, p, tol_of(parent)
            lines.append(f"{head} tol={tol[task]:.3f}{void}")
    claimed, why = gu.claimed_verdict(child_means, parent_means, tol) if child_means else ("no_change", [])
    if failed:
        verdict = f"reject: canary down {' '.join(failed)}"
    else:
        verdict = {"keep": "keep", "down": "reject: claimed down", "no_change": "no_change"}[claimed]
        if why:
            verdict += f" ({' '.join(why)})"
    if failed and claimed != "keep":
        verdict += f"; claimed {claimed}"
    return lines, verdict


def gate_jobs(record: Path) -> tuple[list[Path], list[Path]]:
    """(child jobs, parent jobs) a gate record names on its ``job child|parent <dir>`` lines."""
    child: list[Path] = []
    parent: list[Path] = []
    try:
        text = Path(record).read_text(encoding="utf-8")
    except OSError:
        return child, parent
    for line in text.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0] == "job" and parts[1] in ("child", "parent") and parts[2]:
            (child if parts[1] == "child" else parent).append(Path(parts[2]))
    return child, parent


def _valid_and_void(sample_scores: Callable, job, task: str) -> tuple[list[float], int]:
    """(scores that count, void count) of ``task`` in ``job`` via ``sample_scores(samples=True)``."""
    try:
        rows = list((sample_scores(job, samples=True) or {}).get(task) or [])
    except Exception:  # noqa: BLE001 — an unreadable job has no samples
        return [], 0
    valid = [float(s["score"]) for s in rows
             if isinstance(s, dict) and not s.get("void") and s.get("score") is not None]
    void = sum(1 for s in rows if isinstance(s, dict) and s.get("void"))
    return valid, void


def recompute_rows(results_root: Path, campaign: str, node: str, *, sample_scores: Callable,
                   pipeline_id: str | None = None, iteration: int | None = None):
    """(rows, child jobs, parent jobs, outcome row, state.db) for ``node`` (an id or prefix) of
    ``campaign`` (a results dir name): rows are (task, role, child scores, parent scores, voided
    count) from the samples that count. ``sample_scores`` is the benchmark's
    ``EvolveHooks.sample_scores``. None when the node has no finished iteration."""
    camp = Path(results_root) / campaign
    db = next(iter(sorted(camp.glob("self_evolve/*/state.db"))), None)
    if db is None:
        return None
    conn = lh._connect_ro(db)
    try:
        sql = "SELECT * FROM iteration_outcomes o JOIN nodes n ON n.id = o.node_id WHERE o.node_id LIKE ?"
        args: list = [node + "%"]
        if pipeline_id is not None:
            sql, args = sql + " AND o.pipeline_id = ? AND o.iteration = ?", args + [pipeline_id, int(iteration or 1)]
        row = conn.execute(sql + " ORDER BY o.created_at DESC LIMIT 1", args).fetchone()
        if row is None or (row["outcome"] == "running" and lh._pipeline_alive(conn, row["pipeline_id"])):
            return None
        get_node = lh.db_get_node(conn)
        parent_node = get_node(row["parent_id"]) if row["parent_id"] else None
        record = db.parent / "pipelines" / str(row["pipeline_id"]) / f"iter_{row['iteration']}_gate.txt"
        child_jobs, parent_jobs = gate_jobs(record)
        mini = row["mini_eval_job_path"]
        if mini and Path(mini).is_dir() and not any(Path(mini).resolve() == Path(j).resolve() for j in child_jobs):
            child_jobs.insert(0, Path(mini))             # the iteration's own mini-eval, always
        claimed = list(json.loads(row["claimed_rewards_json"] or "{}") or {})
        canaries = [t for t in json.loads(row["canary_tasks_json"] or "[]") or [] if t not in claimed]
        jobs_of = lh.db_jobs_of(conn)
        rows = []
        for task, role in [(t, "claimed") for t in claimed] + [(t, "canary") for t in canaries]:
            child, voided = [], 0
            for job in child_jobs:
                valid, void = _valid_and_void(sample_scores, job, task)
                child += valid
                voided += void
            base = gu.ancestor_scores(parent_node, get_node, jobs_of, task, sample_scores)[0] \
                if parent_node else []
            parent = list(base) + [v for job in parent_jobs
                                   for v in _valid_and_void(sample_scores, job, task)[0]]
            rows.append((task, role, child, parent, voided))
        return rows, child_jobs, parent_jobs, row, db
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def recompute_gate(results_root: Path, campaign: str, node: str, *, sample_scores: Callable,
                   margin: float = 0.20, tolerance: str = "fixed", k: int = lh.RECOMPUTED_K,
                   pipeline_id: str | None = None, iteration: int | None = None
                   ) -> tuple[Path, list[str]]:
    """(record path, lines) of ``node``'s recomputed gate record. ``tolerance`` is the
    campaign's ``gate_tolerance`` ("fixed" | "parent_sd"), ``margin`` its canary margin.
    Raises LookupError when the node has no finished iteration."""
    got = recompute_rows(results_root, campaign, node, sample_scores=sample_scores,
                         pipeline_id=pipeline_id, iteration=iteration)
    if got is None:
        raise LookupError(f"{node}: no finished iteration in {campaign}; recompute after its gate record")
    rows, child_jobs, parent_jobs, row, db = got
    lines, verdict = judge(rows, k=k, margin=margin, tol_of=lambda p: gu.claim_tolerance(p, tolerance))
    out = [(f"recomputed gate record (R61 void) for {row['node_id']} ({campaign}) iteration "
            f"{row['iteration']} (gate_tolerance {tolerance})"),
           "child jobs: " + " ".join(str(j) for j in sorted(child_jobs)),
           "parent resample jobs: " + (" ".join(str(j) for j in sorted(parent_jobs)) or "-"),
           *lines, f"verdict: {verdict}"]
    path = db.parent / "pipelines" / str(row["pipeline_id"]) / RECORD_NAME.format(i=row["iteration"])
    return path, out


def write_record(path: Path, lines: list[str]) -> Path:
    """Write a :func:`recompute_gate` record (the original gate record is not touched)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
