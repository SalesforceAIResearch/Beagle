"""R44 B (R27): TASKS.json, one row per task of a lineage.

Per task: related_apps; role in this lineage (claimed / canary / held-out / teacher / none);
status from the latest root/parent k-sample result, or for a task with none (held-out) the
latest held-out result ("solved" k/k, "active" 1..k-1, "unsolved" 0/k, "unknown" without one); the latest parent mean (x/k) and its job; the latest held-out
mean (x/k) and its job (the most recent held-out run that has the task); seen (memory/SEEN.json).

Writers: the pipeline after every mini-eval gate and final eval (<campaign run dir>/TASKS.json
and the lineage copy <results>/lineage_<root12>/TASKS.json), and by hand / in the launcher
dry-run::

    python -m beagle.benchmarks.osworld_v2.tasks_report CONFIG [--write]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable

from beagle.benchmarks.osworld_v2 import scores as score_files

ROLES = ("claimed", "canary", "held-out", "teacher", "none")
FILE_NAME = "TASKS.json"


def _gu():
    from beagle.algorithms.darwinx.vendor.evolve import gate_units
    return gate_units


def status_of(scores: list[float]) -> str:
    gu = _gu()
    if not scores:
        return "unknown"
    passes = sum(1 for v in scores if v > gu.PASS_ABOVE)
    if passes == 0:
        return "unsolved"
    return "solved" if passes == len(scores) else "active"


def build(*, claimed: Iterable[str], canaries: Iterable[str], heldout: Iterable[str],
          teachers: Iterable[str] = (), parent_scores_of: Callable[[str], tuple[list[float], str]],
          heldout_jobs: list[Path] = (), seen_data: dict | None = None,
          apps_of: Callable[[str], list[str]] | None = None, extra_tasks: Iterable[str] = ()) -> dict:
    """The TASKS.json body. ``heldout_jobs`` newest first."""
    gu = _gu()
    from beagle.benchmarks.osworld_v2 import seen as seen_mod
    if apps_of is None:
        from beagle.benchmarks.osworld_v2.edit_lint import related_apps as apps_of
    role: dict[str, str] = {}
    for kind, tasks in (("held-out", heldout), ("canary", canaries), ("claimed", claimed),
                        ("teacher", teachers)):
        for task in tasks or []:
            role.setdefault(seen_mod.base_task(str(task)), kind)
    held_scores = [(Path(job), score_files.scores_from_job(job)) for job in heldout_jobs or []]
    tasks = sorted(set(role) | {seen_mod.base_task(str(t)) for t in extra_tasks or []})
    rows = {}
    for task in tasks:
        scores, source = parent_scores_of(task)
        held_job, held = next(((job, s[task]) for job, s in held_scores if s.get(task)), (None, []))
        rows[task] = {
            "related_apps": list(apps_of(task) or []),
            "role": role.get(task, "none"),
            # A held-out task has no parent gate sample; its latest k-sample result is held-out.
            "status": status_of(scores or held),
            "parent": gu.format_mean(scores) if scores else None,
            "parent_job": source or None,
            "heldout": gu.format_mean(held) if held else None,
            "heldout_job": str(held_job) if held_job else None,
            "seen": bool(seen_data) and seen_mod.is_seen(seen_data, task),
        }
    counts = {s: sum(1 for r in rows.values() if r["status"] == s)
              for s in ("active", "solved", "unsolved", "unknown")}
    return {"tasks": rows, "counts": counts}


def summary(body: dict, path: Path | str) -> str:
    c = body.get("counts", {})
    return (f"TASKS.json: {len(body.get('tasks', {}))} tasks, active {c.get('active', 0)}, "
            f"solved {c.get('solved', 0)}, unsolved {c.get('unsolved', 0)}, "
            f"unknown {c.get('unknown', 0)} -> {path}")


def write(body: dict, run_dir: Path, *, results_root: Path | None, root_commit: str) -> list[Path]:
    """<run dir>/TASKS.json and <results>/lineage_<root12>/TASKS.json."""
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    paths = [Path(run_dir) / FILE_NAME]
    if results_root is not None and root_commit:
        paths.append(Path(results_root) / f"lineage_{root_commit[:12]}" / FILE_NAME)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return paths


def lineage_heldout_jobs(results_root: Path, root_commit: str, repo: str) -> list[Path]:
    """Held-out run dirs (``*heldout*``) whose evolvee commit is the root or descends from it,
    newest first."""
    import subprocess
    from beagle.benchmarks.osworld_v2.harvest import _evolvee_sha
    out = []
    runs = sorted(Path(results_root).glob("*heldout*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        sha = _evolvee_sha(run)
        if not sha or not (run / "native").is_dir():
            continue
        ok = sha.startswith(root_commit[:12]) or subprocess.run(
            ["git", "-C", repo, "merge-base", "--is-ancestor", root_commit, sha],
            capture_output=True).returncode == 0
        if ok:
            out.append(run / "native")
    return out


def from_config(config_path: str | Path) -> tuple[dict, Path, Path, str]:
    """(body, run dir, results root, root commit) for a campaign config, before or during a run:
    parent samples from the campaign's latest kept node if its state.db exists, else from
    baseline_from."""
    from beagle.algorithms.darwinx import _launch
    from beagle.algorithms.darwinx import baseline_from as bf
    from beagle.cli._canonical import build_evolution, load
    from beagle.benchmarks.osworld_v2 import seen as seen_mod
    cfg, run_dir, run_name = build_evolution(load(str(config_path)))
    hp = dict(cfg.algorithm.hparams or {})
    rc = cfg.run_config()
    gu = _gu()
    run_dir = Path(run_dir)
    results_root = run_dir.parent
    # R50-3: the lineage root, like the pipeline's _lineage_root_commit (config first).
    root_commit = str(hp.get("lineage_root_commit") or rc.agent.source.ref or "")
    ref = str(rc.agent.source.ref or "")
    repo = str(rc.agent.source.repo or "")
    canaries = [str(t) for t in hp.get("guard_canary_tasks") or []]
    claimed = [str(t) for t in rc.benchmark.task_ids or [] if str(t) not in canaries]
    _launch.prepare_import_path()
    from evolve import lineage_history as lh
    db = run_dir / "self_evolve" / run_name / "state.db"
    parent_scores_of = None
    if db.is_file():
        conn = lh._connect_ro(db)
        row = conn.execute("SELECT id FROM nodes WHERE status = 'completed' ORDER BY updated_at DESC "
                           "LIMIT 1").fetchone()
        if row:
            start = lh.db_get_node(conn)(row["id"])
            parent_scores_of = (lambda t, s=start, c=conn: gu.ancestor_scores(
                s, lh.db_get_node(c), lh.db_jobs_of(c), t, sample_scores=score_files.scores_from_job))
    if parent_scores_of is None:
        jobs = hp.get("baseline_from")
        from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
        hooks = OSWorldEvolveHooks({"options": dict(rc.benchmark.options or {})})
        owners = bf.task_owners(jobs, list(rc.benchmark.task_ids or []), hooks=hooks) if jobs else {}

        def parent_scores_of(task: str) -> tuple[list[float], str]:
            job = owners.get(task)
            return (score_files.scores_for(job, task), str(job)) if job else ([], "")
    try:
        seen_data = seen_mod.load_at(repo, ref) or {}       # the root this campaign starts from
    except Exception:  # noqa: BLE001
        seen_data = {}
    body = build(claimed=claimed, canaries=canaries, heldout=hp.get("lineage_heldout_tasks") or [],
                 parent_scores_of=parent_scores_of,
                 heldout_jobs=lineage_heldout_jobs(results_root, root_commit, repo),
                 seen_data=seen_data)
    return body, run_dir, results_root, root_commit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R44: per-task TASKS.json for a campaign lineage")
    ap.add_argument("config")
    ap.add_argument("--write", action="store_true", help="write the files (default: print summary only)")
    args = ap.parse_args(argv)
    body, run_dir, results_root, root_commit = from_config(args.config)
    target = run_dir / FILE_NAME
    if args.write:
        target = write(body, run_dir, results_root=results_root, root_commit=root_commit)[0]
    print(summary(body, target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
