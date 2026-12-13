"""R62: the "suspicious zeros" table of a gate record.

For every 0.0 sample of a task whose parent mean is >= 0.8 (claimed or canary): the VM instance
its EnvProcess ran on, its step count, the agent errors / retries logged for that episode, the
other failures (0.0 or infra) of the same eval job that started within +-30 min, and a verdict:
"unexplained zero" unless an infra pattern matched (then the pattern is named).

Only counts, ids and sample names leave the logs: no log text is copied, and lines from the
task evaluators (``task_<id>`` loggers) are never read.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

SUSPICIOUS_PARENT_MEAN = 0.8
WINDOW = timedelta(minutes=30)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_LINE_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ (\w+) ([\w.]+)/\d+-EnvProcess-(\d+)\] ?(.*)$")
_EXAMPLE_RE = re.compile(r"\[Example ID\]: (\S+)")
_INSTANCE_RE = re.compile(r"Waiting for instance (i-[0-9a-f]+)")
_RETRY_RE = re.compile(r"retry: \d+/\d+|retrying|requeue", re.IGNORECASE)


def _samples(job: Path) -> dict[str, Path]:
    """sample name -> its directory (native/**/tasks/<sample>/ or tasks/<sample>/)."""
    out: dict[str, Path] = {}
    for path in sorted(Path(job).rglob("*")):
        if path.is_dir() and path.parent.name == "tasks" and "__s" in path.name:
            out.setdefault(path.name, path)
    return out


def _score(sample_dir: Path) -> float | None:
    try:
        return float((sample_dir / "result.txt").read_text().strip().splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None


def episodes(job: Path) -> dict[str, dict]:
    """sample -> {"process", "start", "instance", "errors", "retries"} from native/runner.log.

    An episode starts at its EnvProcess's "[Example ID]: <sample>" line and ends at its
    "Result:" line (lib_run_single) or the process's next episode. Its instance is the last
    "Waiting for instance <id>" of that process inside the episode, else the last one between
    the previous episode's end and its start (the VM created for it)."""
    log = Path(job) / "native" / "runner.log"
    if not log.is_file():
        log = Path(job) / "runner.log"
    eps: dict[str, dict] = {}
    current: dict[str, dict] = {}
    pending: dict[str, str] = {}
    try:
        handle = log.open(encoding="utf-8", errors="replace")
    except OSError:
        return eps
    with handle:
        for raw in handle:
            if "EnvProcess-" not in raw:
                continue
            m = _LINE_RE.match(_ANSI_RE.sub("", raw.rstrip("\n")))
            if not m:
                continue
            stamp, level, module, proc, msg = m.groups()
            if module.startswith("task_"):            # evaluator output: never read
                continue
            ex = _EXAMPLE_RE.search(msg)
            if ex:
                # A VM launched before the episode is used once (R64: never a stale id).
                ep = {"process": f"EnvProcess-{proc}", "instance": pending.pop(proc, None),
                      "start": datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S"), "errors": 0, "retries": 0}
                eps[ex.group(1)] = current[proc] = ep
                continue
            inst = _INSTANCE_RE.search(msg)
            if inst:
                pending[proc] = inst.group(1)
                if proc in current:
                    current[proc]["instance"] = inst.group(1)
                continue
            ep = current.get(proc)
            if ep is None:
                continue
            if module == "lib_run_single" and msg.startswith("Result:"):
                current.pop(proc)                     # teardown / next VM belong to the next one
                continue
            if level in ("ERROR", "CRITICAL"):
                ep["errors"] += 1
            if _RETRY_RE.search(msg):
                ep["retries"] += 1
    return eps


def _steps(sample_dir: Path) -> int | None:
    try:
        return sum(1 for line in (sample_dir / "traj.jsonl").open(encoding="utf-8") if line.strip())
    except OSError:
        return None


def _agent_status(sample_dir: Path) -> str:
    try:
        trace = json.loads((sample_dir / "harness_trace.json").read_text(encoding="utf-8"))
        return f"{trace.get('status')}/{trace.get('reason')}"
    except (OSError, ValueError, AttributeError):
        return "?"


def infra_pattern(sample_dir: Path) -> str | None:
    """The infra classifier's verdict for an episode: its infra.json kind, or the classifier's
    phrase rules applied to its crash.json error text."""
    from beagle.benchmarks.osworld_v2 import episode_infra as ei
    marker = ei.read_infra_error(sample_dir)
    if not marker:
        kind = ei.eval_log_infra(sample_dir)         # R61: a job that was not voided yet
        if kind:
            return kind
    if marker:
        return marker.split(":")[1].strip() if marker.count(":") >= 1 else marker
    try:
        crash = json.loads((sample_dir / "crash.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text = f"{crash.get('error', '')}\n{crash.get('traceback_tail', '')}"
    name, _, message = str(crash.get("error", "")).partition(": ")
    return ei.classify_episode_infra(type(name or "Error", (Exception,), {})(message), text)


def _signals(sample_dir: Path) -> list[str]:
    from beagle.benchmarks.osworld_v2 import episode_infra as ei
    return ei.display_signals(sample_dir)


def rows(job, *, parent_mean_of: Callable[[str], float | None], tasks: Iterable[str]) -> list[dict]:
    """One row per suspicious zero of ``tasks`` in ``job``."""
    job = Path(job)
    want = {str(t) for t in tasks}
    samples = _samples(job)
    eps = episodes(job)
    failures = {}
    for name, d in samples.items():
        score = _score(d)
        infra = infra_pattern(d)
        if infra or (score is not None and score <= 1e-9) or (score is None and name in eps):
            failures[name] = f"INFRA {infra}" if infra else ("0.0" if score is not None else "no result")
    out = []
    for name, d in samples.items():
        task = name.split("__s")[0]
        if task not in want or _score(d) is None or _score(d) > 1e-9:
            continue
        parent = parent_mean_of(task)
        if parent is None or parent < SUSPICIOUS_PARENT_MEAN:
            continue
        ep = eps.get(name, {})
        start = ep.get("start")
        window = sorted(
            f"{other} ({what})" for other, what in failures.items()
            if other != name and start is not None and eps.get(other, {}).get("start") is not None
            and abs(eps[other]["start"] - start) <= WINDOW)
        infra = infra_pattern(d)
        out.append({
            "task": task, "sample": name, "parent_mean": round(float(parent), 3),
            "instance": ep.get("instance") or "?", "process": ep.get("process") or "?",
            "start": start.strftime("%Y-%m-%dT%H:%M:%S") if start else None,
            "steps": _steps(d), "errors": ep.get("errors"), "retries": ep.get("retries"),
            "agent": _agent_status(d), "window_failures": window,
            "verdict": f"infra: {infra}" if infra else "unexplained zero",
            "signals": _signals(d),                      # R69: display only
        })
    return out


def render(table: list[dict]) -> list[str]:
    """The gate-record / run.log lines."""
    if not table:
        return ["suspicious zeros: none"]
    lines = [f"suspicious zeros: {len(table)} (0.0 on a task with parent mean >= {SUSPICIOUS_PARENT_MEAN})"]
    for r in table:
        lines.append(
            f"zero {r['sample']} parent_mean={r['parent_mean']:.2f} instance={r['instance']} "
            f"steps={r['steps'] if r['steps'] is not None else '?'} errors={r['errors'] if r['errors'] is not None else '?'} "
            f"retries={r['retries'] if r['retries'] is not None else '?'} agent={r['agent']} "
            f"window+-30m={', '.join(r['window_failures']) or 'none'} -> {r['verdict']}"
            + "".join(f" [{k} (display only)]" for k in r.get("signals") or []))
    return lines
