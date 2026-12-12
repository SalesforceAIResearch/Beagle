"""R52: when to make the next node a REPAIR child of a near-miss rejected sibling.

A near miss: the sibling was rejected by the gate while claim_rose held for at least one claimed
task, and every failure was a drop (a claimed task below parent - tol, or a canary below parent -
margin) on at most MAX_BROKEN tasks. The gate rules themselves are untouched.

Sample scores come from the benchmark (``sample_scores(job_dir) -> {task: [score, ...]}``,
``EvolveHooks.sample_scores``). ``escalation_unreachable`` (R51) lives in ``gate_units``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

from . import gate_units as gu

MAX_BROKEN = 2


def ensure_notes_column(conn) -> None:
    """Add ``nodes.notes`` (where ``repair_of`` is recorded) to a state.db that lacks it."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()}
    if "notes" not in cols:
        conn.execute("ALTER TABLE nodes ADD COLUMN notes TEXT")
        conn.commit()


def broken_tasks(gate_rows: Iterable[tuple[str, str, list[float], list[float]]], *,
                 tol_of: Callable[[list[float]], float], margin: float) -> tuple[bool, list[str]]:
    """(some claimed task rose per claim_rose, the tasks that dropped) of one gate table.

    ``gate_rows``: (task, role claimed|canary, child scores, parent scores). A row without
    samples on either side is skipped."""
    rose, drops = False, []
    for task, role, child, parent in gate_rows:
        if not child or not parent:
            continue
        c, p = gu.pass_and_partial(child)[1], gu.pass_and_partial(parent)[1]
        if role == "claimed":
            if gu.claim_rose(c, p):
                rose = True
            elif c < p - tol_of(parent) - 1e-9:
                drops.append(task)
        elif not gu.canary_holds(c, p, margin):
            drops.append(task)
    return rose, drops


def near_miss(gate_rows, *, tol_of: Callable[[list[float]], float], margin: float,
              max_broken: int = MAX_BROKEN) -> list[str] | None:
    """The broken tasks when the rejection was a near miss, else None."""
    rose, drops = broken_tasks(gate_rows, tol_of=tol_of, margin=margin)
    if rose and 1 <= len(drops) <= max_broken:
        return drops
    return None


def diagnose(gate_rows, *, tol_of: Callable[[list[float]], float], margin: float,
             max_broken: int = MAX_BROKEN) -> tuple[list[str] | None, str]:
    """(broken tasks, "") for a near miss, else (None, why not) -- R52-2 addendum."""
    rose, drops = broken_tasks(gate_rows, tol_of=tol_of, margin=margin)
    if not rose:
        return None, "no claim_rose"
    if not drops:
        return None, "rose but nothing broken"
    if len(drops) > max_broken:
        return None, f">{max_broken} broken ({' '.join(drops)})"
    return drops, ""


def find_target(results_root, *, base_commit: str, parent_scores_of: Callable[[str], list[float]],
                tol_of: Callable[[list[float]], float], margin: float, sample_scores: Callable,
                exclude: Iterable[str] = (), panel: Iterable[str] | None = None,
                recompute_rows: Callable | None = None) -> tuple[dict | None, str]:
    """R52-2: the repair target, lineage-wide.

    Every campaign state.db under ``results_root`` (``lineage_history.state_dbs``): the most recent rejected node whose PARENT
    COMMIT is ``base_commit`` that is a near miss, is not itself a repair, has not been repaired
    (``repair_of`` searched in every state.db) and -- addendum -- broke only tasks in ``panel``
    (this run's active U canary set; None = no check), so the gate can see the repair work. The
    gate rows compare its mini-eval samples with the base's (``parent_scores_of``).
    ``recompute_rows``: see ``lineage_history.recomputed_gate`` (None = the mini-eval rows).

    Returns (target, line): "target <node> (<campaign>) broke: <tasks>; skipped <node> (<why>); ..."
    or, without a target, "skipped <node> (<why>); ..." -- every candidate on the base is named."""
    import json
    import sqlite3
    from pathlib import Path

    from . import lineage_history as lh

    def scores_for(job, task: str) -> list[float]:
        try:
            return [float(v) for v in (sample_scores(job) or {}).get(task) or []]
        except Exception:  # noqa: BLE001 — an unreadable job has no samples
            return []

    skip = set(exclude)
    want = None if panel is None else {str(t) for t in panel}
    repaired: set[str] = set()
    candidates: list[tuple[str, dict]] = []
    for db in lh.state_dbs(results_root):
        try:
            conn = lh._connect_ro(db)
            notes = lh.notes_column(conn)
            for row in conn.execute(f"SELECT {notes} AS notes FROM nodes n WHERE {notes} IS NOT NULL"):
                try:
                    of = (json.loads(row["notes"] or "{}") or {}).get("repair_of")
                except (TypeError, ValueError):
                    of = None
                if of:
                    repaired.add(str(of))
            rows = conn.execute(
                "SELECT o.node_id, o.outcome, o.mini_eval_job_path, o.claimed_rewards_json, "
                "o.canary_tasks_json, o.reverted_shas_json, o.created_at, o.campaign, n.parent_id, "
                f"{notes} AS notes, "
                "o.pipeline_id, o.iteration, n.status AS node_status, n.commit_sha AS node_commit "
                "FROM iteration_outcomes o JOIN nodes n ON n.id = o.node_id "
                "WHERE o.outcome IN ('reverted_layer3', 'reverted_layer2') "
                "   OR (o.outcome = 'kept' AND n.status = 'no_change')").fetchall()
            get_node = lh.db_get_node(conn)
            for row in rows:
                if row["node_id"] in skip:
                    continue
                parent = get_node(row["parent_id"]) if row["parent_id"] else None
                commit = str(getattr(parent, "commit_sha", "") or "")
                if not commit or not base_commit or not (commit.startswith(base_commit) or base_commit.startswith(commit)):
                    continue
                final = None
                if row["outcome"] == "kept":     # R71: gate kept, subset final rejected
                    ev = conn.execute(
                        "SELECT job_log_path, regressed_tasks_json FROM node_evals WHERE node_id = ? "
                        "AND eval_kind = 'subset_final' ORDER BY created_at DESC LIMIT 1",
                        (row["node_id"],)).fetchone()
                    if ev is None:
                        continue
                    final = {"job": ev["job_log_path"], "regressed": json.loads(ev["regressed_tasks_json"] or "[]") or []}
                candidates.append((str(row["created_at"] or ""), {**dict(row), "_db": db, "_final": final}))
            conn.close()
        except sqlite3.Error:
            continue
    if not candidates:
        return None, "no rejected node on this base commit"
    target, skipped = None, []
    for _when, row in sorted(candidates, key=lambda item: item[0], reverse=True):
        node = str(row["node_id"])
        why = ""
        if row["outcome"] == "reverted_layer2":
            why = "lint reject"
        elif (json.loads(row["notes"] or "{}") or {}).get("repair_of"):
            why = "is a repair"
        elif node in repaired:
            why = "already repaired"
        elif not row["mini_eval_job_path"]:
            why = "no mini-eval job"
        broken = None
        gate = []
        if not why:
            claimed = list(json.loads(row["claimed_rewards_json"] or "{}") or {})
            canaries = [t for t in json.loads(row["canary_tasks_json"] or "[]") or [] if t not in claimed]
            gate = [(t, role, scores_for(row["mini_eval_job_path"], t), parent_scores_of(t))
                    for t, role in [(t, "claimed") for t in claimed] + [(t, "canary") for t in canaries]]
            recomputed = lh.recomputed_gate(Path(results_root), row["_db"], node, row["pipeline_id"],
                                            int(row["iteration"] or 1), recompute_rows=recompute_rows)
            if recomputed:                    # R68: merged escalation samples (and the R61 void)
                gate = [(t, r, c, p or parent_scores_of(t)) for t, r, c, p in recomputed[0]]
            final = row.get("_final")
            if final is not None:
                # R71: claim_rose on the gate's (merged) samples; broken = the final's own regressed
                # list (its per-task tolerance), at most MAX_BROKEN.
                rose, _drops = broken_tasks([g for g in gate if "no verdict" not in g[1]], tol_of=tol_of,
                                            margin=margin)
                dropped = [str(t) for t in final["regressed"]]
                if not rose:
                    broken, why = None, "final reject; no claim_rose at gate"
                elif not dropped:
                    broken, why = None, "final: nothing dropped"
                elif len(dropped) > MAX_BROKEN:
                    broken, why = None, f"final: {len(dropped)} tasks dropped ({' '.join(dropped)})"
                else:
                    broken, why = dropped, ""
                    gate = [(t, role, scores_for(final["job"], t), parent_scores_of(t))
                            for t, role, _c, _p in gate]                 # the final's rows
            else:
                broken, why = diagnose([g for g in gate if "no verdict" not in g[1]], tol_of=tol_of, margin=margin)
            missing = [t for t, _role, _c, parent in gate if not parent]
            if not broken and missing:          # the base samples cannot judge these rows
                why += f"; no base samples for {' '.join(missing)}"
        reverted = json.loads(row["reverted_shas_json"] or "[]") or []
        if row.get("_final") is not None and row["node_commit"]:
            reverted = [row["node_commit"]]                  # R71: the kept node's own commit
        if broken and not reverted:
            broken, why = None, "no reverted commit"
        if broken and want is not None and not set(broken) <= want:
            why = f"broke {' '.join(broken)} outside this run's panel"
            broken = None
        if broken and target is not None:
            why = f"older near miss (broke {' '.join(broken)})"
            broken = None
        if broken:
            final = row.get("_final")
            target = {"node": node, "campaign": row["campaign"], "tasks": broken, "tried": str(reverted[0]),
                      "gate": gate, "mini_job": str(final["job"] if final else row["mini_eval_job_path"]),
                      "source": "final reject" if final else "gate reject"}
        else:
            skipped.append(f"skipped {node[:8]} ({row['campaign']}: {why})")
    head = (f"target {target['node'][:8]} ({target['campaign']}"
            f"{', final reject' if target.get('source') == 'final reject' else ''}) broke: {' '.join(target['tasks'])}"
            if target else "")
    return target, "; ".join(([head] if head else []) + skipped)
