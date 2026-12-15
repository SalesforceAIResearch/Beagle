"""R30: score the root from a stored k-sample job instead of running a baseline.

``baseline_from: <job dir>`` (DarwinX hparam; a list of job dirs, one per task group, R43). The
launcher checks the job before anything starts (:func:`check` with the protocol); the bootstrap
precursor checks it again without the protocol, builds the same eval result a k-sample baseline
returns (:func:`eval_raw`) and stores it as the root's baseline eval. Any failed check refuses
with the reason. Unset (the default), nothing here runs and the baseline eval runs as before.

Checks:
- the job's evolvee commit is the root commit, or (R56, with the evolvee repo) the root's only
  parent with a diff of lineage bookkeeping files only;
- the job's protocol line equals the campaign's, byte for byte (:func:`protocol_line`);
- the job's task set is the campaign panel (claimed + canary), each with exactly k samples;
- no infra: no void sample, and each task ran exactly as many samples as have a score.

Benchmark-specific reads go through the benchmark's ``EvolveHooks``: sample scores through
``sample_scores(job, samples=True)`` (a sample with ``void`` set is an infra sample), the job's
commit and protocol through ``run_identity``, run.json task ids through ``base_task_id``. Only the
job's run config (run.beagle.json, else run.json) and its run.json rows are read here directly.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from beagle.algorithms.darwinx.vendor.evolve import gate_units


class BaselineFromError(RuntimeError):
    """The stored job may not stand in for the root's baseline."""


def _hooks(hooks):
    if hooks is not None:
        return hooks
    from beagle.benchmarks.base import EvolveHooks
    return EvolveHooks()


def generic_protocol(config: dict[str, Any]) -> str:
    """``protocol run_model=… harness=… <option>=… …``: the model, the agent and every scalar
    benchmark option of a run config dict, options in key order."""
    model = ((config.get("model") or {}).get("name")) or ""
    harness = ((config.get("agent") or {}).get("name")) or ""
    options = ((config.get("benchmark") or {}).get("options")) or {}
    parts = [f"run_model={model}", f"harness={harness}"]
    parts += [f"{key}={options[key]}" for key in sorted(options)
              if isinstance(options[key], (str, int, float, bool)) or options[key] is None]
    return "protocol " + " ".join(parts)


def protocol_line(config: dict[str, Any], hooks=None) -> str:
    """The protocol line of a run config dict (run.beagle.json's ``config``, or the campaign
    RunConfig dumped the same way): the benchmark's ``run_identity(config=)`` protocol, else
    :func:`generic_protocol`."""
    line = (_hooks(hooks).run_identity(config=config) or {}).get("protocol")
    return str(line) if line else generic_protocol(config)


def _job_config(job: Path) -> dict:
    """The run config of a job: run.beagle.json (eval jobs), else a ``beagle evaluate`` run
    dir's run.json, which is the same summary shape (R46)."""
    errors = []
    for name in ("run.beagle.json", "run.json"):
        try:
            data = json.loads((Path(job) / name).read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("config"), dict):
                return data["config"]
            errors.append(f"{name}: no config")
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {type(exc).__name__}")
    raise BaselineFromError(f"baseline_from {job}: no readable run config ({'; '.join(errors)})")


def job_protocol_line(job: Path, hooks=None) -> str:
    return protocol_line(_job_config(job), hooks)


def job_commit(job: Path, hooks=None) -> str:
    """The evolvee commit the job ran: the benchmark's ``run_identity(job_dir=)`` commit, else
    (an evaluate run dir) its config's agent.source.ref when that is a commit sha."""
    sha = str((_hooks(hooks).run_identity(job_dir=Path(job)) or {}).get("commit") or "")
    if sha:
        return sha
    try:
        ref = str(((_job_config(job).get("agent") or {}).get("source") or {}).get("ref") or "")
    except BaselineFromError:
        return ""
    return ref if re.fullmatch(r"[0-9a-f]{7,40}", ref) else ""


def _samples(job: Path, hooks) -> dict[str, list[dict]]:
    """task -> the job's samples (``sample_scores(samples=True)`` rows)."""
    try:
        got = _hooks(hooks).sample_scores(Path(job), samples=True) or {}
    except Exception as exc:  # an unreadable job cannot stand in
        raise BaselineFromError(f"baseline_from {job}: samples unreadable: {exc!r}") from exc
    return {str(t): [s for s in rows if isinstance(s, dict)] for t, rows in got.items()}


def _scores(rows: list[dict]) -> list[float]:
    return [float(s["score"]) for s in rows if not s.get("void") and s.get("score") is not None]


def _void(rows: list[dict]) -> list[dict]:
    return [s for s in rows if s.get("void")]


def scores_from_job(job, hooks=None) -> dict[str, list[float]]:
    """task -> the scores of the job's samples that count (void samples left out)."""
    return {t: v for t, v in ((t, _scores(rows)) for t, rows in _samples(Path(job), hooks).items()) if v}


def _run_rows(job: Path, hooks=None) -> dict[str, int] | None:
    """task -> number of samples run.json says ran, or None without per-sample rows."""
    try:
        data = json.loads((Path(job) / "run.json").read_text(encoding="utf-8"))
        rows = data["per_task_results"]
    except (OSError, ValueError, KeyError, TypeError):
        return None   # no per-sample rows (an evaluate run dir's run.json is a summary)
    base = _hooks(hooks).base_task_id
    counts: dict[str, int] = {}
    for row in rows or []:
        task = str(base(str(row.get("task_id") or "")))
        counts[task] = counts.get(task, 0) + 1
    return counts


def is_multi(jobs) -> bool:
    """R43: ``baseline_from`` given as a list of jobs."""
    return isinstance(jobs, (list, tuple))


def check(jobs, *, root_sha: str, tasks: list[str], k: int, protocol: str | None = None,
          repo: str | None = None, hooks=None,
          bookkeeping: Callable[[str], bool] | None = None) -> list[str]:
    """Validate ``jobs`` (one job dir, or a list of them, R43); return the run.log lines, or
    raise :class:`BaselineFromError`. ``bookkeeping`` (R56, with ``repo``): which changed paths
    a bookkeeping commit between the job's commit and the root may hold."""
    kw = {"root_sha": root_sha, "tasks": tasks, "k": k, "protocol": protocol, "repo": repo,
          "hooks": hooks, "bookkeeping": bookkeeping}
    if is_multi(jobs):
        return _check_many([Path(j) for j in jobs], **kw)
    return _check_one(Path(jobs), **kw)


def _commit_ok(job: Path, root_sha: str, repo: str | None, hooks,
               bookkeeping: Callable[[str], bool] | None) -> str:
    """The commit check line, or BaselineFromError. The job's commit is the root/base commit;
    or (R56, ``repo`` and ``bookkeeping`` given) the base's only parent, with a diff of
    bookkeeping files only."""
    sha = job_commit(job, hooks)
    root = str(root_sha or "")
    if sha and root and (sha.startswith(root) or root.startswith(sha)) and min(len(sha), len(root)) >= 7:
        return f"commit {sha} == root {root}: ok"
    if sha and root and repo and bookkeeping is not None:
        def git(*args: str) -> str | None:
            proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                                  check=False)
            return proc.stdout.strip() if proc.returncode == 0 else None
        line = git("rev-list", "--parents", "-n", "1", root)
        full_job = git("rev-parse", f"{sha}^{{commit}}")
        parents = (line or "").split()[1:]
        if full_job and parents == [full_job]:
            files = [f for f in (git("diff", "--name-only", full_job, root) or "").splitlines() if f]
            bad = [f for f in files if not bookkeeping(f)]
            if not bad:
                return (f"commit {sha} is the bookkeeping parent of {root} "
                        f"(files: {' '.join(files) or 'none'}): ok")
            raise BaselineFromError(f"baseline_from {job}: evolvee commit {sha} is the parent of {root}, "
                                    f"but the commit between them changes {' '.join(bad)}")
    raise BaselineFromError(f"baseline_from {job}: evolvee commit {sha or 'missing'} "
                            f"is not the root commit {root or 'unknown'}")


def _protocol_ok(job: Path, protocol: str, hooks) -> str:
    theirs = job_protocol_line(job, hooks)
    if theirs != protocol:
        raise BaselineFromError(f"baseline_from {job}: protocol differs\n  job:      "
                                f"{theirs}\n  campaign: {protocol}")
    return theirs


def _check_task(job: Path, task: str, rows: list[dict], ran: dict[str, int] | None, k: int) -> list[float]:
    """The k scores of ``task`` in ``job``, or BaselineFromError (infra, missing samples, k)."""
    void = _void(rows)
    if void:
        raise BaselineFromError(f"baseline_from {job}: {task} has {len(void)} infra sample(s)")
    values = _scores(rows)
    if ran is not None and ran.get(task, 0) != len(values):
        raise BaselineFromError(f"baseline_from {job}: {task} ran {ran.get(task, 0)} sample(s) "
                                f"but {len(values)} have a score (infra)")
    if len(values) != int(k):
        raise BaselineFromError(f"baseline_from {job}: {task} has {len(values)} samples, "
                                f"the campaign k is {k}")
    return values


def _check_many(jobs: list[Path], *, root_sha: str, tasks: list[str], k: int,
                protocol: str | None, repo: str | None, hooks,
                bookkeeping: Callable[[str], bool] | None) -> list[str]:
    """Each panel task from exactly one listed job, k samples, no infra in its samples; every
    job at the root commit and on the campaign protocol. Tasks beyond the panel are ignored."""
    if not jobs:
        raise BaselineFromError("baseline_from: the job list is empty")
    want = sorted(dict.fromkeys(str(t) for t in tasks))
    lines = [f"baseline_from {len(jobs)} jobs"]
    owner: dict[str, Path] = {}
    samples_of: dict[Path, dict[str, list[dict]]] = {}
    for job in jobs:
        if not job.is_dir():
            raise BaselineFromError(f"baseline_from {job}: not a directory")
        lines.append(f"baseline_from {job.name}: " + _commit_ok(job, root_sha, repo, hooks, bookkeeping))
        if protocol is not None:
            theirs = _protocol_ok(job, protocol, hooks)
            lines.append(f"baseline_from {job.name}: {theirs} == campaign: ok")
        samples = _samples(job, hooks)
        samples_of[job] = samples
        extra = sorted(set(samples) - set(want))
        if extra:
            lines.append(f"baseline_from {job.name}: ignoring tasks not in the panel: {extra}")
        for task in sorted(set(samples) & set(want)):
            if task in owner:
                raise BaselineFromError(f"baseline_from: {task} is in two listed jobs "
                                        f"({owner[task]} and {job}); list it in one only")
            owner[task] = job
    missing = [t for t in want if t not in owner]
    if missing:
        raise BaselineFromError(f"baseline_from: no listed job has {missing} (panel {want})")
    scores: dict[str, list[float]] = {}
    for task in want:
        job = owner[task]
        scores[task] = _check_task(job, task, samples_of[job][task], _run_rows(job, hooks), k)
    for job in jobs:
        mine = [t for t in want if owner[t] == job]
        lines.append(f"baseline_from {job} -> {mine}")
    lines.append(f"baseline_from tasks {want} x k={k}, infra 0: ok")
    lines += [f"{t} {gate_units.format_mean(scores[t])}" for t in want]
    return lines


def _check_one(job: Path, *, root_sha: str, tasks: list[str], k: int, protocol: str | None,
               repo: str | None, hooks, bookkeeping: Callable[[str], bool] | None) -> list[str]:
    """R30: one job holding exactly the panel."""
    job = Path(job)
    if not job.is_dir():
        raise BaselineFromError(f"baseline_from {job}: not a directory")
    lines = [f"baseline_from {job}"]
    lines.append("baseline_from " + _commit_ok(job, root_sha, repo, hooks, bookkeeping))
    if protocol is not None:
        theirs = _protocol_ok(job, protocol, hooks)
        lines.append(f"baseline_from {theirs} == campaign: ok")
    samples = _samples(job, hooks)
    void = sorted(s.get("sample") or "?" for rows in samples.values() for s in _void(rows))
    if void:
        raise BaselineFromError(f"baseline_from {job}: {len(void)} infra sample(s): {void[:5]}")
    want = sorted(dict.fromkeys(str(t) for t in tasks))
    if sorted(samples) != want:
        raise BaselineFromError(f"baseline_from {job}: task set {sorted(samples)} "
                                f"is not the campaign panel {want}")
    ran = _run_rows(job, hooks)
    scores = {task: _check_task(job, task, samples[task], ran, k) for task in want}
    lines.append(f"baseline_from tasks {want} x k={k}, infra 0: ok")
    lines += [f"{task} {gate_units.format_mean(scores[task])}" for task in want]
    return lines


def task_owners(jobs, tasks: list[str], hooks=None) -> dict[str, Path]:
    """task -> the job its samples come from (after :func:`check` passed)."""
    if not is_multi(jobs):
        return {str(t): Path(jobs) for t in tasks}
    want = {str(t) for t in tasks}
    owner: dict[str, Path] = {}
    for job in map(Path, jobs):
        for task in _samples(job, hooks):
            if task in want:
                owner.setdefault(task, job)
    return owner


def _sample_dirs(job: Path, names: set[str]) -> list[Path]:
    """The first directory under ``job`` named after each sample (walk order: sorted)."""
    found: dict[str, Path] = {}
    for dirpath, dirnames, _files in os.walk(job):
        dirnames.sort()
        for name in dirnames:
            if name in names and name not in found:
                found[name] = Path(dirpath) / name
    return list(found.values())


def _mirror(src: Path, dest: Path) -> None:
    """``dest`` holds ``src``'s tree with every file a symlink to the original."""
    for dirpath, _dirs, files in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        (dest / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            link = dest / rel / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to((Path(dirpath) / name).resolve())


def combined_job(jobs, tasks: list[str], dest: Path, hooks=None) -> Path:
    """R43: one directory holding, per panel task, its owner job's sample directories (at their
    path inside that job, every file a symlink), so a single job_log_path serves the parent
    means, counts and traces through ``sample_scores``. ``sources.json`` names each task's job."""
    dest = Path(dest)
    owners = task_owners(jobs, tasks, hooks)
    for task, job in owners.items():
        names = {str(s.get("sample")) for s in _samples(job, hooks).get(task, []) if s.get("sample")}
        for sample in _sample_dirs(job, names):
            _mirror(sample, dest / sample.relative_to(job))
    # R45/R46: the jobs share one protocol (checked); link one config-bearing summary as
    # run.beagle.json (an evaluate run dir's run.json has the same shape).
    for job in dict.fromkeys(owners.values()):
        if (dest / "run.beagle.json").exists():
            break
        for name in ("run.beagle.json", "run.json"):
            try:
                ok = isinstance(json.loads((job / name).read_text(encoding="utf-8")).get("config"), dict)
            except (OSError, ValueError, AttributeError):
                ok = False
            if ok:
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "run.beagle.json").symlink_to((job / name).resolve())
                break
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sources.json").write_text(json.dumps({t: str(j) for t, j in owners.items()},
                                                  indent=2, sort_keys=True) + "\n")
    return dest


def eval_raw(job, *, tasks: list[str], k: int, hooks=None) -> dict[str, Any]:
    """The run.json shape a k-sample baseline (``run_full_avg_k``) builds, from the job's sample
    scores. ``job`` is one job dir (for a list, the :func:`combined_job`)."""
    scores = scores_from_job(job, hooks)
    rows = []
    for task in tasks:
        values = scores[task]
        passes = sum(1 for v in values if v > gate_units.PASS_ABOVE)
        rate = passes / len(values)
        rows.append({"task_id": task, "reward": rate, "resolved": rate >= 1.0,
                     "passes": passes, "n_samples": len(values)})
    return {
        "per_task_results": rows,
        "errors": [],
        "totals": {"num_tasks": len(rows),
                   "num_tasks_resolved": sum(1 for r in rows if r["reward"] >= 1.0),
                   "num_tasks_errored": 0},
        "_avg_at_k": int(k),
    }
