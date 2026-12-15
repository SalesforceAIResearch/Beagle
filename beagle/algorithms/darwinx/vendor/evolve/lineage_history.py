"""R44: what was tried on this lineage, and what it broke, for the skill proposer's prompts.

Source: every campaign state.db under the results root (:func:`state_dbs`: a run dir's own
``<root>/self_evolve/*/state.db`` and its campaigns' ``<root>/*/self_evolve/*/state.db``; the
pipeline passes its ``reports_root``, or ``lineage_results_root`` when set), opened read-only. A node belongs to the
lineage when its parent's commit is the lineage root commit or a descendant of it (git, in the
evolvee repo). Evaluated nodes only (a running iteration is skipped). No index file: the
state.dbs are already the record of every node.

Per node: id, campaign, outcome, a one-sentence reason built from the data, the gate table
(child vs parent mean (x/k) per claimed task and canary, the numbers the gate record prints),
the held-out table when a held-out run exists for the tried commit and its parent, and the
tried skill diff vs its parent (the caller's ``skill_pathspec``, cut to 6000 chars). Same parent
commit first, then most recent first; the whole block is capped at 30000 chars.

Benchmark-specific readers are parameters: ``sample_scores(job_dir) -> {task: [score, ...]}``
(``EvolveHooks.sample_scores``), and optionally ``heldout_jobs`` (evolvee commit -> held-out job),
``partial_job`` (a stopped pipeline's partial mini-eval job) and ``recompute_rows`` (merged gate
samples). Without them the history has no held-out tables, skips stopped nodes and shows the
mini-eval rows.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import gate_units as gu
from .gate_units import ancestor_scores
from .lineage_files import LineageFiles

SampleScores = Callable[[object], dict]

HEADER = ("These were tried on the same parent and failed. Do not repeat them. Pay special "
          "attention to the tasks each one broke.")
BLOCK_CAP = 30000
DIFF_CAP = 6000
#: The rule each gate line states (the fixed tolerances; R42 parent_sd campaigns print their own).
_OUTCOME_LABEL = {
    "kept": "kept",
    "reverted_layer3": "gate rejected",
    "reverted_layer2": "lint reject",
    "no_commits": "no commits",
    "analyze_failed": "analyze failed",
    "implement_failed": "implement failed",
}


@dataclass
class _Node:
    id: str
    parent_id: str | None
    commit_sha: str | None
    job_log_path: str | None


def _connect_ro(db: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def notes_column(conn, alias: str = "n") -> str:
    """``<alias>.notes`` when the nodes table has the column (a near-miss repair adds it), else
    ``NULL`` so the query still runs on a state.db that never had a repair."""
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()}
    except sqlite3.Error:
        cols = set()
    return f"{alias}.notes" if "notes" in cols else "NULL"


def db_get_node(conn) -> Callable[[str], _Node | None]:
    def get(node_id: str) -> _Node | None:
        row = conn.execute("SELECT id, parent_id, commit_sha, job_log_path FROM nodes WHERE id = ?",
                           (node_id,)).fetchone()
        return _Node(row["id"], row["parent_id"], row["commit_sha"], row["job_log_path"]) if row else None
    return get


def db_jobs_of(conn) -> Callable[[object], list[str]]:
    """A node's jobs, in the order the pipeline's parent walk reads them."""
    def jobs(node) -> list[str]:
        out: list[str] = []
        try:
            out += [r[0] for r in conn.execute(
                "SELECT mini_eval_job_path FROM iteration_outcomes WHERE node_id = ? AND "
                "mini_eval_job_path IS NOT NULL ORDER BY created_at DESC", (node.id,)) if r[0]]
        except sqlite3.Error:
            pass
        if getattr(node, "job_log_path", None):
            out.append(str(node.job_log_path))
        try:
            out += [r[0] for r in conn.execute(
                "SELECT job_log_path FROM node_evals WHERE node_id = ? AND job_log_path IS NOT NULL "
                "ORDER BY created_at DESC", (node.id,)) if r[0]]
        except sqlite3.Error:
            pass
        return out
    return jobs


@dataclass
class Attempt:
    node: str
    campaign: str
    parent: str | None
    parent_commit: str
    tried_commit: str
    outcome: str
    reason: str
    created_at: str
    gate: list[tuple[str, str, list[float], list[float]]] = field(default_factory=list)
    hypothesis: str = ""
    heldout: list[tuple[str, list[float], list[float]]] = field(default_factory=list)
    diff: str = ""


def _json(text, default):
    try:
        value = json.loads(text) if text else default
    except (TypeError, ValueError):
        return default
    return value if value is not None else default


def state_dbs(results_root: Path) -> list[Path]:
    """Every campaign state.db under ``results_root``, sorted. Two shapes: a run dir (the
    pipeline's own ``reports_root``: ``self_evolve/*/state.db``) and a shared results root holding
    run dirs (``lineage_results_root``: ``*/self_evolve/*/state.db``). Every reader goes through
    here, so none hard-codes the layout."""
    root = Path(results_root)
    return sorted(set(root.glob("self_evolve/*/state.db")) | set(root.glob("*/self_evolve/*/state.db")))


def heldout_jobs(results_root: Path, commit_of: Callable[[Path], str]) -> dict[str, Path]:
    """Evolvee commit -> the most recent held-out run dir (``*heldout*`` run names).

    ``commit_of(run_dir)`` -> the evolvee commit that run evaluated, and "" when it is not a
    usable job; how a run records its commit is the benchmark's business."""
    found: dict[str, Path] = {}
    for run in sorted(Path(results_root).glob("*heldout*"), key=lambda p: p.stat().st_mtime):
        sha = commit_of(run)
        if sha:
            found[sha] = run
    return found


def _for_commit(jobs: dict[str, Path], commit: str) -> Path | None:
    for sha, job in jobs.items():
        if commit and (sha.startswith(commit) or commit.startswith(sha)) and min(len(sha), len(commit)) >= 7:
            return job
    return None


#: R59: the lint_rules_block() rule each lint reason breaks, and its short name.
LINT_RULE_NAMES = {1: "copied instruction words", 2: "absolute or home path", 4: "grading word",
                   5: "task id", 6: "run path or artifact", 7: "literal from a task"}


def mask_task_ids(text: str, tasks: Iterable[str]) -> str:
    """Every occurrence of one of ``tasks`` as its own token (not inside a longer word or
    number) -> <task id>. Longer ids first, so an id that contains another is masked whole."""
    import re
    ids = sorted({str(t) for t in tasks if str(t)}, key=len, reverse=True)
    if not ids or not text:
        return text
    pattern = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(t) for t in ids) + r")(?![\w])")
    return pattern.sub("<task id>", text)


def lint_items(campaign_dir: Path, pipeline_id: str, iteration: int,
               mask: Callable[[str], str] | None = None) -> list[str]:
    """R59: one item per reason of iter_<i>_lint.txt: "rule N (name) in <file>: <the offending
    span(s)>". The n-grams / paths come from the details lines; a claimed task is "a claimed
    task", and ``mask`` (e.g. :func:`mask_task_ids` over the known task ids) hides task ids."""
    import re
    mask = mask or (lambda text: text)
    path = campaign_dir / "pipelines" / str(pipeline_id) / f"iter_{iteration}_lint.txt"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    body = [ln for ln in lines[1:] if ln.strip() and not ln.startswith("inherited")]
    grams: dict[str, list[str]] = {}
    hosts: dict[str, list[str]] = {}
    reasons = []
    for ln in body:
        file, _, rest = ln.partition(": ")
        m = re.match(r"n-gram (.+) from claimed task \S+$", rest)
        if m:
            grams.setdefault(file, []).append(m.group(1))
            continue
        m = re.match(r"path (.+)$", rest)
        if m and not rest.startswith("path in"):
            hosts.setdefault(file, []).append(m.group(1))
            continue
        reasons.append((file, rest))

    def item(rule: int | None, file: str, quote: str) -> str:
        name = f"rule {rule} ({LINT_RULE_NAMES[rule]})" if rule else "unnumbered rule"
        return mask(f"{name} in {file}: {quote}")

    out = []
    for file, rest in reasons:
        if rest.startswith("copies claimed instruction text"):
            out.append(item(1, file, ", ".join(grams.get(file, [])) + " (words shared with a claimed task)"))
        elif rest.startswith("absolute or home path"):
            out.append(item(2, file, ", ".join(hosts.get(file, [])) or rest))
        elif rest.startswith("run path in "):
            out.append(item(6, file, rest[len("run path in "):]))
        elif rest.startswith("matched "):
            m = re.match(r"matched ('[^']*'|\"[^\"]*\") in (.+)$", rest)
            out.append(item(4, file, f"{m.group(1)} in {m.group(2)}" if m else rest))
        elif rest.startswith("grader string "):
            out.append(item(4, file, rest[len("grader string "):]))
        elif rest.startswith("quotes verifier output "):
            out.append(item(4, file, "verifier output " + rest[len("quotes verifier output "):]))
        elif rest.startswith("names a task id in "):
            out.append(item(5, file, rest[len("names a task id in "):]))
        elif rest.startswith(("instruction text ", "task-specific literal ")):
            out.append(item(7, file, rest))
        else:
            out.append(item(None, file, rest))
    return out


#: R49 addendum: the "## Hypothesis" paragraph quoted per entry.
HYPOTHESIS_CAP = 600


def hypothesis_of(plan_text: str) -> str:
    """The analyze plan's "## Hypothesis" section (heading excluded), capped at HYPOTHESIS_CAP."""
    import re
    match = re.search(r"(?ms)^##\s*Hypothesis\s*$\n(.*?)(?=^#{1,2} |\Z)", plan_text or "")
    if not match:
        return ""
    text = " ".join(match.group(1).split())
    return text if len(text) <= HYPOTHESIS_CAP else text[:HYPOTHESIS_CAP - 3] + "..."


def _plan_hypothesis(campaign_dir: Path, pipeline_id: str, iteration: int) -> str:
    try:
        plan = (campaign_dir / "prompts" / str(pipeline_id) / f"iter_{iteration}_plan.md").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return hypothesis_of(plan)


def _reason(outcome: str, db_reason: str, gate, failed_canaries, lint: list[str]) -> str:
    if outcome == "kept":
        return "kept"
    if outcome == "reverted_layer2":
        return "lint reject: " + ("; ".join(lint) if lint else (db_reason or "?"))
    if outcome == "reverted_layer3" and gate:
        parts = []
        for task, role, child, parent in gate:
            if not child or not parent:
                continue
            c, p = gu.pass_and_partial(child)[1], gu.pass_and_partial(parent)[1]
            floor = p - (gu.CLAIM_NOISE_TOL if role == "claimed" else 0.20)
            if c < floor - 1e-9:
                parts.append(f"{'canary ' if role == 'canary' else ''}{task} {c:.3f}<{floor:.3f}")
        if parts:
            return "gate down: " + ", ".join(parts)
        risen = [t for t, role, child, parent in gate if role == "claimed" and child and parent and
                 gu.claim_rose(gu.pass_and_partial(child)[1], gu.pass_and_partial(parent)[1])]
        return "gate no_change: no claimed task rose enough" if not risen else (db_reason or "gate rejected")
    return f"{outcome}: {db_reason}" if db_reason else outcome


def _git(repos: Iterable[str], *args: str) -> str | None:
    for repo in repos:
        if not repo:
            continue
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc.stdout
    return None


def _skill_diff(repos: list[str], parent_commit: str, tried: str, pathspec: str) -> str:
    """``git diff parent tried -- pathspec`` (the evolvee's skill files), cut to DIFF_CAP."""
    if not parent_commit or not tried or parent_commit == tried:
        return ""
    out = _git(repos, "diff", parent_commit, tried, "--", pathspec)
    if out is None:
        return "(diff not available)"
    return out if len(out) <= DIFF_CAP else out[:DIFF_CAP] + f"\n... (diff cut at {DIFF_CAP} chars)"


def _in_lineage(repos: list[str], root_commit: str, parent_commit: str | None) -> bool:
    if not parent_commit:
        return False
    if parent_commit == root_commit:
        return True
    for repo in repos:
        proc = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", root_commit,
                               parent_commit], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return True
        if proc.returncode == 1:
            return False
    return False


STALE_HEARTBEAT_S = 30 * 60


def _pipeline_alive(conn, pipeline_id: str, *, now: float | None = None) -> bool:
    """A pipeline is still running when its pid lives on this host and its heartbeat is fresh."""
    import socket
    import time
    from datetime import datetime
    try:
        row = conn.execute("SELECT host, pid, heartbeat_at FROM pipelines WHERE id = ?",
                           (pipeline_id,)).fetchone()
    except sqlite3.Error:
        return False
    if row is None:
        return False
    host = str(row["host"] or "")
    pid_alive = (not host or host == socket.gethostname().split(".")[0]) and bool(row["pid"]) and \
        Path(f"/proc/{int(row['pid'])}").exists()
    try:
        beat = datetime.fromisoformat(str(row["heartbeat_at"])).timestamp()
    except (TypeError, ValueError):
        beat = 0.0
    return pid_alive and ((now or time.time()) - beat) < STALE_HEARTBEAT_S


#: R68: rows of a recomputed record with fewer valid child samples than this have no verdict.
RECOMPUTED_K = 5
CANARY_HERE = " (canary here: numbers only)"


def recomputed_gate(results_root: Path, db: Path, node_id: str, pipeline_id: str, iteration: int,
                    *, recompute_rows: Callable | None = None, k: int = RECOMPUTED_K):
    """R68: (gate rows, reason or None) from the MERGED samples of this iteration -- the mini-eval
    plus its escalation jobs on the child side, ancestor samples plus parent resamples
    (``recompute_rows(results_root, campaign, node_id, pipeline_id=, iteration=)`` -> (rows of
    (task, role, child, parent, voided), ...)), so a table shows what the gate pooled (0.61 (4/8),
    not the mini-eval's 0.38 (1/5)). A task left with fewer than ``k`` valid samples after an infra
    void is marked "no verdict". The reason is the R61 recomputed record's verdict when
    ``pipelines/<id>/iter_<i>_gate.recomputed.txt`` exists, else None (the caller derives it).
    None when there is no ``recompute_rows`` or the rows cannot be built (the caller keeps the
    mini-eval rows). ``recompute_rows`` gets the run dir holding ``db`` (its parent and name), so
    both :func:`state_dbs` shapes of ``results_root`` resolve to the same campaign."""
    if recompute_rows is None:
        return None
    try:
        run_dir = Path(db).resolve().parents[2]          # <run dir>/self_evolve/<campaign>/state.db
        got = recompute_rows(run_dir.parent, run_dir.name, node_id, pipeline_id=pipeline_id,
                             iteration=iteration)
    except Exception:  # noqa: BLE001 — fall back to the mini-eval rows
        return None
    if not got:
        return None
    gate, notes = [], []
    for task, role, child, parent, voided in got[0]:
        if voided and len(child) < k:
            role = f"{role} (infra-voided {voided}, {len(child)} valid: no verdict)"
            notes.append(f"{task} infra-voided ({len(child)} valid, insufficient)")
        gate.append((task, role, child, parent))
    path = Path(db).parent / "pipelines" / str(pipeline_id) / f"iter_{iteration}_gate.recomputed.txt"
    if not path.is_file():
        return gate, None
    verdict = next((ln[len("verdict: "):] for ln in reversed(path.read_text().splitlines())
                    if ln.startswith("verdict: ")), "recomputed")
    return gate, "recomputed gate (R61 infra void): " + verdict + ("; " + "; ".join(notes) if notes else "")


def collect(results_root: Path, *, root_commit: str, repos: list[str], sample_scores: SampleScores,
            skill_pathspec: str = "*SKILL.md", exclude: Iterable[str] = (), hide: Iterable[str] = (),
            mark: Iterable[str] = (), heldout_jobs: dict[str, Path] | None = None,
            partial_job: Callable | None = None, recompute_rows: Callable | None = None,
            mask: Callable[[str], str] | None = None) -> list[Attempt]:
    """Every evaluated lineage node in every campaign under ``results_root``. ``hide``: tasks
    left out of every table and reason (held-out, R46 pending). ``mark`` (R68): the current
    run's canaries -- their rows keep the numbers, marked "(canary here: numbers only)".

    ``partial_job(run_dir, iteration, pipeline_id)`` -> (job, done, total) of a pipeline stopped
    during its mini-eval, or None; without it stopped nodes are not listed (R49 item 1)."""
    hidden = {str(t) for t in hide}
    marked = {str(t) for t in mark}
    results_root = Path(results_root)
    skip = set(exclude)
    heldout = dict(heldout_jobs or {})

    def scores_for(job, task: str) -> list[float]:
        try:
            return [float(v) for v in (sample_scores(job) or {}).get(task) or []]
        except Exception:  # noqa: BLE001 — an unreadable job has no samples
            return []

    attempts: list[Attempt] = []
    for db in state_dbs(results_root):
        try:
            conn = _connect_ro(db)
            rows = conn.execute(
                "SELECT o.node_id, o.pipeline_id, o.iteration, o.stage, o.outcome, o.reason, o.created_at, "
                "o.mini_eval_job_path, o.claimed_rewards_json, o.canary_tasks_json, "
                "o.failed_canaries_json, o.reverted_shas_json, o.committed_shas_json, o.campaign, "
                f"n.parent_id, n.commit_sha, {notes_column(conn)} AS notes "
                "FROM iteration_outcomes o JOIN nodes n ON n.id = o.node_id "
                "WHERE o.outcome IS NOT NULL").fetchall()
        except sqlite3.Error:
            continue
        get_node = db_get_node(conn)
        jobs_of = db_jobs_of(conn)
        for row in rows:
            if row["node_id"] in skip:
                continue
            if row["outcome"] == "failed" and not row["mini_eval_job_path"]:
                continue        # R67: a pipeline that died before its mini-eval tried nothing
            stopped = None
            if row["outcome"] == "running":
                # R49: a node stopped during mini-eval with a committed SKILL diff is listed with
                # its partial means; one still running, or stopped before any commit, is not.
                committed = _json(row["committed_shas_json"], [])
                if partial_job is None or row["stage"] != "mini_eval" or not committed \
                        or _pipeline_alive(conn, row["pipeline_id"]):
                    continue
                got = partial_job(db.parents[2], int(row["iteration"] or 1), row["pipeline_id"])
                if got is None:
                    continue
                stopped = (got[0], committed[0], (int(got[1]), int(got[2])))
            parent = get_node(row["parent_id"]) if row["parent_id"] else None
            parent_commit = (parent.commit_sha if parent else "") or ""
            if not _in_lineage(repos, root_commit, parent_commit):
                continue
            reverted = _json(row["reverted_shas_json"], [])
            tried = reverted[0] if reverted else (row["commit_sha"] or "")
            claimed = list(_json(row["claimed_rewards_json"], {}) or {})
            mini_job = row["mini_eval_job_path"]
            if stopped:
                mini_job, tried = str(stopped[0]), stopped[1]
                try:
                    claimed = list(_json(conn.execute("SELECT selected_tasks_json FROM pipelines WHERE id = ?",
                                                      (row["pipeline_id"],)).fetchone()[0], []))
                except (sqlite3.Error, TypeError):
                    claimed = []
            canaries = [c for c in _json(row["canary_tasks_json"], []) if c not in claimed]
            gate = []
            if mini_job:
                for task, role in [(t, "claimed") for t in claimed] + [(t, "canary") for t in canaries]:
                    if task in hidden:
                        continue
                    child = scores_for(mini_job, task)
                    parent_scores = ancestor_scores(parent, get_node, jobs_of, task, sample_scores)[0] \
                        if parent else []
                    gate.append((task, role, child, parent_scores))
            held = []
            child_job, parent_job = _for_commit(heldout, tried), _for_commit(heldout, parent_commit)
            if child_job and parent_job and child_job != parent_job:
                child_scores = sample_scores(child_job) or {}
                parent_scores = sample_scores(parent_job) or {}
                held = [(t, list(child_scores[t]), list(parent_scores.get(t, []))) for t in sorted(child_scores)
                        if t not in hidden]
            lint = lint_items(db.parent, row["pipeline_id"], int(row["iteration"] or 1), mask) \
                if row["outcome"] == "reverted_layer2" else []
            recomputed = None if (stopped or not mini_job) else recomputed_gate(
                results_root, db, row["node_id"], row["pipeline_id"], int(row["iteration"] or 1),
                recompute_rows=recompute_rows)
            if recomputed:                                                  # R68 item 1
                gate = [r for r in recomputed[0] if r[0] not in hidden]
            if stopped:
                done, total = stopped[2]
                outcome = f"stopped at {done}/{total} samples"
                reason = (f"stopped by the operator during mini-eval at {done}/{total} samples; "
                          "the means below are partial (x/k = samples found)")
            elif recomputed and recomputed[1]:
                outcome = _OUTCOME_LABEL.get(row["outcome"], row["outcome"])
                reason = recomputed[1]
            else:
                outcome = _OUTCOME_LABEL.get(row["outcome"], row["outcome"])
                reason = _reason(row["outcome"], row["reason"] or "", gate,
                                 _json(row["failed_canaries_json"], []), lint)
            gate = [(t, role + (CANARY_HERE if t in marked else ""), c, p) for t, role, c, p in gate]
            repair_of = (_json(row["notes"], {}) or {}).get("repair_of") if row["notes"] else None
            if repair_of:
                outcome += f" (repair of {str(repair_of)[:8]})"     # R52
            attempts.append(Attempt(
                node=row["node_id"], campaign=row["campaign"], parent=row["parent_id"],
                parent_commit=parent_commit, tried_commit=tried,
                outcome=outcome,
                reason=reason,
                created_at=row["created_at"] or "", gate=gate, heldout=held,
                hypothesis=_plan_hypothesis(db.parent, row["pipeline_id"], int(row["iteration"] or 1)),
                diff=_skill_diff(repos, parent_commit, tried, skill_pathspec)))
        conn.close()
    return attempts


def attempt_class(a: Attempt) -> str:
    """R49: "gate" for nodes with gate data (gate rejected, kept, stopped with partial means),
    else the outcome (lint reject, ...)."""
    return "gate" if a.gate else a.outcome.split(":")[0]


def order(attempts: list[Attempt], same_parent_commit: str) -> list[Attempt]:
    """R49: gate-evaluated nodes before the rest (lint rejects carry no gate data); within a
    class, same parent commit first, then most recent first."""
    return sorted(attempts, key=lambda a: (attempt_class(a) != "gate", a.parent_commit != same_parent_commit,
                                           tuple(-ord(ch) for ch in a.created_at)))


def _table(rows, *, roles: bool) -> str:
    out = []
    for row in rows:
        if roles:
            task, role, child, parent = row
            out.append(f"| {task} | {role} | {gu.format_mean(child)} | {gu.format_mean(parent)} |")
        else:
            task, child, parent = row
            out.append(f"| {task} | {gu.format_mean(child)} | {gu.format_mean(parent)} |")
    head = ("| task | role | child mean (x/k) | parent mean (x/k) |\n|---|---|---|---|" if roles
            else "| task | child mean (x/k) | parent mean (x/k) |\n|---|---|---|")
    return head + "\n" + "\n".join(out)


def render_one(a: Attempt) -> str:
    parts = [f"#### node {a.node[:8]} ({a.campaign}): {a.outcome}", f"Reason: {a.reason}."]
    if a.hypothesis:
        parts.append(f"Hypothesis: {a.hypothesis}")
    if a.gate:
        parts.append("Gate (mean (passes/samples found)):\n" + _table(a.gate, roles=True))
    if a.heldout:
        parts.append("Held-out (mean (passes/samples found)):\n" + _table(a.heldout, roles=False))
    if a.diff:
        parts.append("Skill diff vs its parent:\n```diff\n" + a.diff.rstrip() + "\n```")
    return "\n\n".join(parts)


#: R50: the first FULL_RECENT nodes (in ``order``) keep the full entry; older ones are compact.
FULL_RECENT = 3
COMPACT_CAP = 800


def _diff_headings(diff: str) -> list[str]:
    """The skill section headings (``#``-lines) the diff touches or shows as context."""
    import re
    seen: list[str] = []
    for line in re.findall(r"(?m)^[ +-](#{1,6} .+)$", diff or ""):
        if line not in seen:
            seen.append(line)
    return seen


def render_compact(a: Attempt) -> str:
    """Reason + gate table + the diff's section headings, at most COMPACT_CAP chars."""
    parts = [f"#### node {a.node[:8]} ({a.campaign}): {a.outcome} (compact)", f"Reason: {a.reason}."]
    if a.hypothesis:
        parts.append(f"Hypothesis: {a.hypothesis[:200]}")
    if a.gate:
        parts.append(_table(a.gate, roles=True))
    heads = _diff_headings(a.diff)
    if heads:
        parts.append("Skill sections in its diff: " + "; ".join(h.strip() for h in heads))
    text = "\n".join(parts)
    return text if len(text) <= COMPACT_CAP else text[:COMPACT_CAP - 3] + "..."


def render(attempts: list[Attempt], *, same_parent_commit: str, cap: int = BLOCK_CAP,
           full: int = FULL_RECENT) -> tuple[str, int]:
    """(block, nodes shown). The first ``full`` nodes (R49 order) are full entries, every older
    one compact (R50), so under the cap no node is dropped before all older ones are compact.
    Empty when nothing was tried."""
    if not attempts:
        return "", 0
    text, shown = "### Lineage history\n\n" + HEADER, 0
    ordered = order(attempts, same_parent_commit)
    for index, a in enumerate(ordered):
        piece = "\n\n" + (render_one(a) if index < full else render_compact(a))
        if len(text) + len(piece) > cap:
            from collections import Counter
            classes = Counter(attempt_class(x) for x in ordered[shown:])
            detail = ", ".join(f"{n} {c}" for c, n in sorted(classes.items()))
            text += f"\n\n(cut at {cap} chars: {len(ordered) - shown} older attempt(s) not shown: {detail})"
            break
        text += piece
        shown += 1
    return text, shown


def lineage_child_jobs(results_root: Path, *, root_commit: str, repos: list[str],
                       exclude: Iterable[str] = ()) -> list[tuple[str, str]]:
    """R45: (node id, mini-eval job) of every earlier child in the lineage (rejected ones
    included), most recent first. The same lineage test as :func:`collect`."""
    skip = set(exclude)
    found: list[tuple[str, str, str]] = []
    for db in state_dbs(results_root):
        try:
            conn = _connect_ro(db)
            rows = conn.execute(
                "SELECT o.node_id, o.mini_eval_job_path, o.created_at, n.parent_id FROM iteration_outcomes o "
                "JOIN nodes n ON n.id = o.node_id WHERE o.mini_eval_job_path IS NOT NULL").fetchall()
        except sqlite3.Error:
            continue
        get_node = db_get_node(conn)
        for row in rows:
            if row["node_id"] in skip:
                continue
            parent = get_node(row["parent_id"]) if row["parent_id"] else None
            if _in_lineage(repos, root_commit, (parent.commit_sha if parent else "") or ""):
                found.append((row["created_at"] or "", row["node_id"], row["mini_eval_job_path"]))
        conn.close()
    return [(node, job) for _when, node, job in sorted(found, reverse=True)]


def _trace_stats_tasks(path: Path) -> list[tuple[str, str]]:
    """(task, what) from an iter_<i>_trace_stats.txt: teachers, claimed traces, self-contrast."""
    import re
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        if line.startswith("teacher_tasks="):
            out += [(t.strip(), "teacher") for t in line.split("=", 1)[1].split(",")
                    if t.strip() and t.strip() != "none"]
        m = re.match(r"(?:self_contrast )?task=([^\s,;]+)", line)
        if m:
            out.append((m.group(1), "self_contrast" if line.startswith("self_contrast") else "trace"))
    return out


def lineage_seen(results_root: Path, *, root_commit: str, repos: list[str],
                 files: LineageFiles | None = None) -> dict[str, list[str]]:
    """R50-4: every task any node of the lineage saw, rejected and stopped nodes included:
    the SEEN.json (``files``) of each node's committed / reverted commits (git, worktree or
    origin), and each iteration's trace_stats (teachers, claimed traces, self-contrast). task ->
    evidence strings ("<node8> <campaign> <what>")."""
    files = files or LineageFiles()
    evidence: dict[str, list[str]] = {}

    def add(task: str, what: str) -> None:
        task = files.base_task(str(task))
        evidence.setdefault(task, [])
        if what not in evidence[task]:
            evidence[task].append(what)

    for db in state_dbs(results_root):
        try:
            conn = _connect_ro(db)
            rows = conn.execute(
                "SELECT o.node_id, o.pipeline_id, o.iteration, o.campaign, o.committed_shas_json, "
                "o.reverted_shas_json, n.parent_id FROM iteration_outcomes o "
                "JOIN nodes n ON n.id = o.node_id").fetchall()
        except sqlite3.Error:
            continue
        get_node = db_get_node(conn)
        for row in rows:
            parent = get_node(row["parent_id"]) if row["parent_id"] else None
            if not _in_lineage(repos, root_commit, (parent.commit_sha if parent else "") or ""):
                continue
            label = f"{str(row['node_id'])[:8]} {row['campaign']}"
            stats = db.parent / "pipelines" / str(row["pipeline_id"]) / f"iter_{int(row['iteration'] or 1)}_trace_stats.txt"
            for task, what in _trace_stats_tasks(stats):
                add(task, f"{label} {what}")
            for sha in _json(row["reverted_shas_json"], []) + _json(row["committed_shas_json"], []):
                text = _git(repos, "show", f"{sha}:{files.seen_rel}")
                if text:
                    try:
                        for task in files.parse(text):
                            add(task, f"{label} SEEN.json@{str(sha)[:8]}")
                    except (ValueError, TypeError):
                        pass
                    break
        conn.close()
    return evidence


TASKS_BLOCK_CAP = 2000


def tasks_block(attempts: list[Attempt], tasks: list[tuple[str, str]],
                parent_scores_of: Callable[[str], list[float]], *, cap: int = TASKS_BLOCK_CAP) -> str:
    """R68 item 5: per active / canary task of this run (never held-out or pending -- the
    caller passes only these): the parent mean (x/k), the latest lineage child that measured
    it (node, its role there, mean vs that child's parent) and whether it raised / broke /
    held there. At most ``cap`` chars."""
    if not tasks:
        return ""
    lines = ["### Tasks of this run",
             ("Parent = the node you start from. Latest = the most recent lineage child that measured the "
              "task (raised = claim_rose; broke = below its parent by more than 0.05 claimed / 0.20 "
              "canary)."), ""]
    recent = sorted(attempts, key=lambda a: a.created_at, reverse=True)
    for task, role in tasks:
        parent = parent_scores_of(task)
        line = f"- {task} ({role} here): parent {gu.format_mean(parent) if parent else 'no samples'}"
        for a in recent:
            hit = next(((r, c, p) for t, r, c, p in a.gate if t == task and c), None)
            if hit is None:
                continue
            there, child, theirs = hit
            there = there.replace(CANARY_HERE, "")
            if "no verdict" in there:
                result = "no verdict (infra-voided)"
            elif not theirs:
                result = "no parent samples"
            else:
                cm, pm = gu.pass_and_partial(child)[1], gu.pass_and_partial(theirs)[1]
                if there.startswith("claimed") and gu.claim_rose(cm, pm):
                    result = "raised"
                elif cm < pm - (gu.CLAIM_NOISE_TOL if there.startswith("claimed") else 0.20) - 1e-9:
                    result = "broke"
                else:
                    result = "held"
            line += (f"; latest {a.node[:8]} ({a.campaign}, {there.split(' (')[0]} there): "
                     f"{gu.format_mean(child)} vs {gu.format_mean(theirs)} -> {result}")
            break
        else:
            line += "; no lineage child measured it"
        lines.append(line)
    text = "\n".join(lines)
    return text if len(text) <= cap else text[:cap - 3] + "..."
