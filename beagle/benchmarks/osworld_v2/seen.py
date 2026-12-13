"""Seen-set bookkeeping (R25): which tasks a node has seen, in ``memory/SEEN.json``.

A task is seen by a node once any of its traces or its instruction entered a prompt of that
node or an ancestor (claimed, teacher, or self-contrast). The file is::

    {task_id: [{"kind": "claimed"|"teacher"|"self_contrast", "node", "pipeline", "trace_path"}]}

It is written by the pipeline only, committed with ``memory/``, and inherited through git
(a child branches from its parent's commit). The proposer may not edit it (the iteration is
rejected), lint skips its contents, and nothing at episode time reads it: every loader reads
``memory/<app>/SKILL.md`` (or top-level ``memory/*.md``) only.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Iterable

SEEN_REL = "memory/SEEN.json"
HELDOUT_REL = "memory/HELDOUT.json"
#: Pipeline-owned files under memory/: never in a sandbox or a prompt, never edited by the
#: proposer, exempt from the task-id lint (R25, R27).
LINEAGE_FILES = (SEEN_REL, HELDOUT_REL)
#: claimed/canary: a trace in the sandbox; teacher: a teacher trace; self_contrast: a trace in
#: the self-contrast section; instruction: only the task's instruction text was readable (R27).
KINDS = ("claimed", "canary", "teacher", "self_contrast", "instruction", "prior_attempt",
         "repair_trace")


def base_task(task: str) -> str:
    """``073__s4`` -> ``073``."""
    return str(task).split("__s", 1)[0]


def parse(text: str | None) -> dict[str, list[dict[str, Any]]]:
    """A SEEN.json body; empty or malformed text is an error, not an empty set."""
    if text is None:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("SEEN.json is not an object")
    out: dict[str, list[dict[str, Any]]] = {}
    for task, rows in data.items():
        if not isinstance(rows, list):
            raise ValueError(f"SEEN.json entry for {task} is not a list")
        out[str(task)] = [dict(row) for row in rows if isinstance(row, dict)]
    return out


def load(monet_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    path = Path(monet_dir) / SEEN_REL
    return parse(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_at(repo: str | Path, ref: str) -> dict[str, list[dict[str, Any]]] | None:
    """SEEN.json of ``repo@ref``; None when that commit has no SEEN.json (it predates R25)."""
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{SEEN_REL}"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or "")
        if "does not exist" in detail or "exists on disk, but not in" in detail:
            return None
        raise RuntimeError(f"cannot read {SEEN_REL} at {ref}: {detail.strip()[:200]}")
    return parse(proc.stdout)


def entry(kind: str, *, node: str | None, pipeline: str | None, trace_path: str | None) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown seen kind {kind!r}")
    return {"kind": kind, "node": node, "pipeline": pipeline, "trace_path": trace_path}


def prompt_entries(pieces: Iterable[dict], teachers: Iterable[tuple[str, Any]], *,
                   node: str | None, pipeline: str | None,
                   self_contrast: Iterable[dict] = ()) -> list[tuple[str, dict[str, Any]]]:
    """(task, entry) for every included trace piece, every teacher, every self-contrast trace."""
    out: list[tuple[str, dict[str, Any]]] = []
    for item in pieces or []:
        if item.get("included"):
            out.append((base_task(item["task"]), entry("claimed", node=node, pipeline=pipeline,
                                                       trace_path=str(item.get("traj") or "") or None)))
    for task, path in teachers or []:
        out.append((base_task(task), entry("teacher", node=node, pipeline=pipeline,
                                           trace_path=str(path) if path else None)))
    for item in self_contrast or []:
        if not item.get("included", True):
            continue
        row = entry("self_contrast", node=node, pipeline=pipeline,
                    trace_path=str(item.get("traj") or "") or None)
        source = str(item.get("source") or "parent")
        if source.startswith("child:"):
            row["source_node"] = source.split(":", 1)[1]      # R45: an earlier child's sample
        out.append((base_task(item["task"]), row))
    return out


def prior_attempt_entries(attempts: Iterable[Any], *, node: str | None,
                          pipeline: str | None) -> list[tuple[str, dict[str, Any]]]:
    """R44: one kind=prior_attempt entry per (gate-table task, prior node) of the lineage
    history; ``prior_node`` names the attempt. No traces are shown, so no trace_path."""
    out: list[tuple[str, dict[str, Any]]] = []
    for attempt in attempts or []:
        for task, *_rest in getattr(attempt, "gate", None) or []:
            row = entry("prior_attempt", node=node, pipeline=pipeline, trace_path=None)
            row["prior_node"] = getattr(attempt, "node", None)
            out.append((base_task(task), row))
    return out


def sandbox_entries(sandbox: str | Path, *, claimed: Iterable[str], node: str | None,
                    pipeline: str | None) -> list[tuple[str, dict[str, Any]]]:
    """(task, entry) for every task whose trace or instruction file the stage sandbox holds.

    What the proposer could read, not only what the prompt included (R27): every
    ``context/failing/<sample>/`` trace (claimed, or canary for any other task), every
    ``context/teachers/<task>/`` file, and every ``context/instructions/<task>.txt`` of a task
    with no trace in the sandbox (kind instruction).
    """
    root = Path(sandbox) / "context"
    claimed_ids = {base_task(t) for t in claimed}
    out: list[tuple[str, dict[str, Any]]] = []
    traced: set[str] = set()
    for traj in sorted((root / "failing").glob("*/*")):
        if traj.is_file():
            task = base_task(traj.parent.name)
            traced.add(task)
            kind = "claimed" if task in claimed_ids else "canary"
            out.append((task, entry(kind, node=node, pipeline=pipeline,
                                    trace_path=f"context/failing/{traj.parent.name}/{traj.name}")))
    for path in sorted((root / "teachers").glob("*/*")):
        if path.is_file():
            task = base_task(path.parent.name)
            traced.add(task)
            out.append((task, entry("teacher", node=node, pipeline=pipeline,
                                    trace_path=f"context/teachers/{path.parent.name}/{path.name}")))
    for path in sorted((root / "instructions").glob("*.txt")):
        task = base_task(path.stem)
        if task not in traced:
            out.append((task, entry("instruction", node=node, pipeline=pipeline, trace_path=None)))
    return out


def missing_exposure(data: dict[str, list[dict]], exposure: Iterable[tuple[str, dict]]) -> list[str]:
    """Sandbox exposure (``sandbox_entries`` rows) with no SEEN entry of that kind."""
    gaps = []
    for task, row in exposure or []:
        if not any(r.get("kind") == row.get("kind") for r in data.get(base_task(task), [])):
            gaps.append(f"{row.get('kind')}:{base_task(task)}")
    return list(dict.fromkeys(gaps))


def parse_heldout(text: str | None) -> dict[str, Any] | None:
    """memory/HELDOUT.json: {"tasks": [...], "frozen_at": node, "source": ...}; None if absent."""
    if text is None:
        return None
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError("HELDOUT.json needs a tasks list")
    out = {"tasks": [base_task(t) for t in data["tasks"]], "frozen_at": data.get("frozen_at"),
           "source": data.get("source")}
    if data.get("appended"):
        out["appended"] = list(data["appended"])      # R46 one-time appends
    return out


def dumps_heldout(tasks: Iterable[str], *, frozen_at: str | None, source: str,
                  appended: list[dict] | None = None) -> str:
    """R46: ``appended`` records each one-time append ({"tasks", "at", "source"})."""
    body = {"tasks": sorted({base_task(t) for t in tasks}), "frozen_at": frozen_at, "source": source}
    if appended:
        body["appended"] = list(appended)
    return json.dumps(body, indent=2, sort_keys=True) + "\n"


def show_at(repo: str | Path, ref: str, rel: str) -> str | None:
    """``git show ref:rel``; None when the commit has no such file."""
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel}"], capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr or ""
        if "does not exist" in detail or "exists on disk, but not in" in detail:
            return None
        raise RuntimeError(f"cannot read {rel} at {ref}: {detail.strip()[:200]}")
    return proc.stdout


def merge(base: dict[str, list[dict]], additions: Iterable[tuple[str, dict]]) -> dict[str, list[dict]]:
    """``base`` (the parent's) plus ``additions``, without duplicate rows. Never drops a row."""
    out = {task: [dict(row) for row in rows] for task, rows in (base or {}).items()}
    for task, row in additions:
        rows = out.setdefault(str(task), [])
        if row not in rows:
            rows.append(dict(row))
    return out


def dumps(data: dict[str, list[dict]]) -> str:
    return json.dumps({k: data[k] for k in sorted(data)}, indent=2, sort_keys=True) + "\n"


def missing(data: dict[str, list[dict]], pieces: Iterable[dict], teacher_tasks: Iterable[str],
            self_contrast: Iterable[dict] = ()) -> list[str]:
    """Prompt content with no SEEN entry: ``kind:task`` labels. Empty means consistent."""
    gaps: list[str] = []

    def has(task: str, kind: str) -> bool:
        return any(row.get("kind") == kind for row in data.get(base_task(task), []))

    for item in pieces or []:
        if item.get("included") and not has(item["task"], "claimed"):
            gaps.append(f"claimed:{base_task(item['task'])}")
    for task in teacher_tasks or []:
        if not has(task, "teacher"):
            gaps.append(f"teacher:{base_task(task)}")
    for item in self_contrast or []:
        if item.get("included", True) and not has(item["task"], "self_contrast"):
            gaps.append(f"self_contrast:{base_task(item['task'])}")
    return list(dict.fromkeys(gaps))


def seen_tasks(data: dict[str, list[dict]] | None) -> set[str]:
    return {base_task(t) for t, rows in (data or {}).items() if rows}


def is_seen(data: dict[str, list[dict]] | None, task: str) -> bool:
    return base_task(task) in seen_tasks(data)


def heldout_conflicts(tasks: Iterable[str], data: dict[str, list[dict]] | None) -> list[str]:
    """Held-out tasks the node has seen (a launch must refuse when this is non-empty)."""
    seen = seen_tasks(data)
    return sorted({base_task(t) for t in tasks if base_task(t) in seen})
