"""Lineage bookkeeping files the pipeline owns: SEEN.json, HELDOUT.json and PROVENANCE sidecars.

SEEN.json (R25, R27) records which tasks a node has seen. A task is seen by a node once any of its
traces or its instruction entered a prompt or proposer sandbox of that node or an ancestor. The
file maps ``{task_id: [{"kind", "node", "pipeline", "trace_path"}, ...]}``.

HELDOUT.json (R27, R46) is the lineage's frozen held-out set:
``{"tasks": [...], "frozen_at": node, "source": ..., "appended": [...]}``.

Both are written by the pipeline only. They are committed in the evolvee next to its skills and
inherited through git (a child branches from its parent's commit). The proposer may not edit them,
the diff scans skip them, and nothing at episode time reads them.

Where they live is the evolvee's business. ``LineageFiles(root)`` names a directory inside the
evolvee checkout ("" = the checkout root). The pipeline takes it from the evolvee's skill-path
markers. Task and sample ids are normalised by ``base_task``: the benchmark's
``EvolveHooks.base_task_id``, identity by default.
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

SEEN_NAME = "SEEN.json"
HELDOUT_NAME = "HELDOUT.json"
PROVENANCE_NAME = "PROVENANCE.json"
#: claimed/canary: a trace in the sandbox; teacher: a teacher trace; self_contrast: a trace in
#: the self-contrast section; instruction: only the task's instruction text was readable (R27);
#: prior_attempt: a lineage-history gate row (R44); repair_trace: a repair-block trace (R52).
KINDS = ("claimed", "canary", "teacher", "self_contrast", "instruction", "prior_attempt",
         "repair_trace")


def _identity(task: str) -> str:
    return str(task)


def skill_root() -> str:
    """The evolvee directory that holds its skills and the lineage files: the first configured
    skill-path marker that names a relative directory (``skill_path_markers``, e.g.
    ``memory/``), else "" (the checkout root)."""
    from . import generalization
    for marker in generalization._surface_paths("DARWINX_GATE_SKILL_PATH_MARKERS", ()):
        if marker.endswith("/") and not marker.startswith("/") and marker.strip("/"):
            return marker.strip("/")
    return ""


def show_at(repo: str | Path, ref: str, rel: str) -> str | None:
    """``git show ref:rel``; None when the commit has no such file."""
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel}"], capture_output=True, text=True,
                          check=False)
    if proc.returncode != 0:
        detail = proc.stderr or ""
        if "does not exist" in detail or "exists on disk, but not in" in detail:
            return None
        raise RuntimeError(f"cannot read {rel} at {ref}: {detail.strip()[:200]}")
    return proc.stdout


def diff_files(diff_text: str) -> list[str]:
    """The ``b/`` paths a unified diff touches, in order."""
    out: list[str] = []
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
            if path not in out:
                out.append(path)
    return out


def drop_files(diff_text: str, keep: Callable[[str], bool]) -> str:
    """``diff_text`` without the file sections whose path ``keep`` rejects.

    A section starts at ``diff --git`` (or at ``--- `` when the diff has no git headers) and its
    path is the ``+++ b/`` (or, for a deletion, the ``--- a/``) line."""
    if not diff_text:
        return diff_text
    lines = diff_text.splitlines(keepends=True)
    git_style = any(line.startswith("diff --git ") for line in lines)
    sections: list[list[str]] = []
    current: list[str] = []
    for idx, line in enumerate(lines):
        if git_style:
            starts = line.startswith("diff --git ")
        else:
            starts = line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ ")
        if starts and current:
            sections.append(current)
            current = []
        current.append(line)
    if current:
        sections.append(current)
    out: list[str] = []
    for section in sections:
        path = None
        for line in section:
            if line.startswith("@@"):
                break
            if line.startswith("+++ b/"):
                path = line[6:].rstrip("\r\n")
                break
            if line.startswith("--- a/"):
                path = line[6:].rstrip("\r\n")
        if path is None or keep(path):
            out.extend(section)
    return "".join(out)


class LineageFiles:
    """The lineage files of one evolvee layout.

    ``root``: the directory (relative to the evolvee checkout) that holds SEEN.json and
    HELDOUT.json; "" for the checkout root. ``base_task``: task/sample id -> task id.
    """

    def __init__(self, root: str = "", base_task: Callable[[str], str] | None = None) -> None:
        self.root = str(root or "").strip().strip("/")
        self.base_task = base_task or _identity

    def _rel(self, name: str) -> str:
        return f"{self.root}/{name}" if self.root else name

    @property
    def seen_rel(self) -> str:
        return self._rel(SEEN_NAME)

    @property
    def heldout_rel(self) -> str:
        return self._rel(HELDOUT_NAME)

    @property
    def files(self) -> tuple[str, str]:
        """The pipeline-owned files: never in a sandbox or a prompt, never edited by the proposer."""
        return (self.seen_rel, self.heldout_rel)

    def is_bookkeeping(self, path: str) -> bool:
        """SEEN.json, HELDOUT.json, or a PROVENANCE.json sidecar under the root: exempt from the
        diff scans (task ids are their content) and from the lane scope checks (R37)."""
        path = str(path or "").strip().lstrip("/")
        if path in self.files:
            return True
        under = (not self.root) or path.startswith(self.root + "/")
        return under and path.rsplit("/", 1)[-1] == PROVENANCE_NAME

    # ── SEEN.json ───────────────────────────────────────────────────────────────

    @staticmethod
    def parse(text: str | None) -> dict[str, list[dict[str, Any]]]:
        """A SEEN.json body; empty or malformed text is an error, not an empty set."""
        if text is None:
            return {}
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("SEEN.json is not an object")  # noqa: TRY004 — callers catch ValueError
        out: dict[str, list[dict[str, Any]]] = {}
        for task, rows in data.items():
            if not isinstance(rows, list):
                raise ValueError(f"SEEN.json entry for {task} is not a list")  # noqa: TRY004
            out[str(task)] = [dict(row) for row in rows if isinstance(row, dict)]
        return out

    @staticmethod
    def dumps(data: dict[str, list[dict]]) -> str:
        return json.dumps({k: data[k] for k in sorted(data)}, indent=2, sort_keys=True) + "\n"

    def load(self, checkout: str | Path) -> dict[str, list[dict[str, Any]]]:
        path = Path(checkout) / self.seen_rel
        return self.parse(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def load_at(self, repo: str | Path, ref: str) -> dict[str, list[dict[str, Any]]] | None:
        """SEEN.json of ``repo@ref``; None when that commit has no SEEN.json."""
        text = show_at(repo, ref, self.seen_rel)
        return None if text is None else self.parse(text)

    @staticmethod
    def entry(kind: str, *, node: str | None, pipeline: str | None, trace_path: str | None) -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(f"unknown seen kind {kind!r}")
        return {"kind": kind, "node": node, "pipeline": pipeline, "trace_path": trace_path}

    def prompt_entries(self, pieces: Iterable[dict], teachers: Iterable[tuple[str, Any]], *,
                       node: str | None, pipeline: str | None,
                       self_contrast: Iterable[dict] = ()) -> list[tuple[str, dict[str, Any]]]:
        """(task, entry) for every included trace piece, every teacher, every self-contrast trace."""
        base = self.base_task
        out: list[tuple[str, dict[str, Any]]] = []
        for item in pieces or []:
            if item.get("included"):
                out.append((base(item["task"]), self.entry(
                    "claimed", node=node, pipeline=pipeline, trace_path=str(item.get("traj") or "") or None)))
        for task, path in teachers or []:
            out.append((base(task), self.entry("teacher", node=node, pipeline=pipeline,
                                               trace_path=str(path) if path else None)))
        for item in self_contrast or []:
            if not item.get("included", True):
                continue
            row = self.entry("self_contrast", node=node, pipeline=pipeline,
                             trace_path=str(item.get("traj") or "") or None)
            source = str(item.get("source") or "parent")
            if source.startswith("child:"):
                row["source_node"] = source.split(":", 1)[1]      # R45: an earlier child's sample
            out.append((base(item["task"]), row))
        return out

    def prior_attempt_entries(self, attempts: Iterable[Any], *, node: str | None,
                              pipeline: str | None) -> list[tuple[str, dict[str, Any]]]:
        """R44: one kind=prior_attempt entry per (gate-table task, prior node) of the lineage
        history; ``prior_node`` names the attempt. No traces are shown, so no trace_path."""
        out: list[tuple[str, dict[str, Any]]] = []
        for attempt in attempts or []:
            for task, *_rest in getattr(attempt, "gate", None) or []:
                row = self.entry("prior_attempt", node=node, pipeline=pipeline, trace_path=None)
                row["prior_node"] = getattr(attempt, "node", None)
                out.append((self.base_task(task), row))
        return out

    def sandbox_entries(self, sandbox: str | Path, *, claimed: Iterable[str], node: str | None,
                        pipeline: str | None) -> list[tuple[str, dict[str, Any]]]:
        """(task, entry) for every task whose trace or instruction file the stage sandbox holds.

        What the proposer could read, not only what the prompt included (R27): every
        ``context/failing/<sample>/`` trace (claimed, or canary for any other task), every
        ``context/teachers/<task>/`` file, and every ``context/instructions/<task>.txt`` of a task
        with no trace in the sandbox (kind instruction).
        """
        base = self.base_task
        root = Path(sandbox) / "context"
        claimed_ids = {base(t) for t in claimed}
        out: list[tuple[str, dict[str, Any]]] = []
        traced: set[str] = set()
        for traj in sorted((root / "failing").glob("*/*")):
            if traj.is_file():
                task = base(traj.parent.name)
                traced.add(task)
                kind = "claimed" if task in claimed_ids else "canary"
                out.append((task, self.entry(kind, node=node, pipeline=pipeline,
                                             trace_path=f"context/failing/{traj.parent.name}/{traj.name}")))
        for path in sorted((root / "teachers").glob("*/*")):
            if path.is_file():
                task = base(path.parent.name)
                traced.add(task)
                out.append((task, self.entry("teacher", node=node, pipeline=pipeline,
                                             trace_path=f"context/teachers/{path.parent.name}/{path.name}")))
        for path in sorted((root / "instructions").glob("*.txt")):
            task = base(path.stem)
            if task not in traced:
                out.append((task, self.entry("instruction", node=node, pipeline=pipeline, trace_path=None)))
        return out

    def merge(self, base: dict[str, list[dict]], additions: Iterable[tuple[str, dict]]) -> dict[str, list[dict]]:
        """``base`` (the parent's) plus ``additions``, without duplicate rows. Never drops a row."""
        out = {task: [dict(row) for row in rows] for task, rows in (base or {}).items()}
        for task, row in additions:
            rows = out.setdefault(str(task), [])
            if row not in rows:
                rows.append(dict(row))
        return out

    def missing(self, data: dict[str, list[dict]], pieces: Iterable[dict], teacher_tasks: Iterable[str],
                self_contrast: Iterable[dict] = ()) -> list[str]:
        """Prompt content with no SEEN entry: ``kind:task`` labels. Empty means consistent."""
        base = self.base_task
        gaps: list[str] = []

        def has(task: str, kind: str) -> bool:
            return any(row.get("kind") == kind for row in data.get(base(task), []))

        for item in pieces or []:
            if item.get("included") and not has(item["task"], "claimed"):
                gaps.append(f"claimed:{base(item['task'])}")
        for task in teacher_tasks or []:
            if not has(task, "teacher"):
                gaps.append(f"teacher:{base(task)}")
        for item in self_contrast or []:
            if item.get("included", True) and not has(item["task"], "self_contrast"):
                gaps.append(f"self_contrast:{base(item['task'])}")
        return list(dict.fromkeys(gaps))

    def missing_exposure(self, data: dict[str, list[dict]], exposure: Iterable[tuple[str, dict]]) -> list[str]:
        """Sandbox exposure (``sandbox_entries`` rows) with no SEEN entry of that kind."""
        base = self.base_task
        gaps = []
        for task, row in exposure or []:
            if not any(r.get("kind") == row.get("kind") for r in data.get(base(task), [])):
                gaps.append(f"{row.get('kind')}:{base(task)}")
        return list(dict.fromkeys(gaps))

    def seen_tasks(self, data: dict[str, list[dict]] | None) -> set[str]:
        return {self.base_task(t) for t, rows in (data or {}).items() if rows}

    def is_seen(self, data: dict[str, list[dict]] | None, task: str) -> bool:
        return self.base_task(task) in self.seen_tasks(data)

    def heldout_conflicts(self, tasks: Iterable[str], data: dict[str, list[dict]] | None) -> list[str]:
        """Held-out tasks the node has seen (a held-out evaluation must refuse when non-empty)."""
        seen = self.seen_tasks(data)
        return sorted({self.base_task(t) for t in tasks if self.base_task(t) in seen})

    # ── HELDOUT.json ────────────────────────────────────────────────────────────

    def parse_heldout(self, text: str | None) -> dict[str, Any] | None:
        """HELDOUT.json: {"tasks": [...], "frozen_at": node, "source": ...}; None if absent."""
        if text is None:
            return None
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            raise ValueError("HELDOUT.json needs a tasks list")  # noqa: TRY004
        out = {"tasks": [self.base_task(t) for t in data["tasks"]], "frozen_at": data.get("frozen_at"),
               "source": data.get("source")}
        if data.get("appended"):
            out["appended"] = list(data["appended"])      # R46 one-time appends
        return out

    def dumps_heldout(self, tasks: Iterable[str], *, frozen_at: str | None, source: str,
                      appended: list[dict] | None = None) -> str:
        """R46: ``appended`` records each one-time append ({"tasks", "at", "source"})."""
        body = {"tasks": sorted({self.base_task(t) for t in tasks}), "frozen_at": frozen_at, "source": source}
        if appended:
            body["appended"] = list(appended)
        return json.dumps(body, indent=2, sort_keys=True) + "\n"

    # ── PROVENANCE.json (skill disclosure) ──────────────────────────────────────

    def provenance_rel(self, skill_rel: str) -> str | None:
        """The PROVENANCE.json sidecar beside a skill file; None when that is not bookkeeping
        (outside the root)."""
        parent = str(skill_rel or "").strip().lstrip("/").rsplit("/", 1)
        rel = f"{parent[0]}/{PROVENANCE_NAME}" if len(parent) == 2 else PROVENANCE_NAME
        return rel if self.is_bookkeeping(rel) else None

    @staticmethod
    def dumps_provenance(records: Iterable[tuple[str, str]]) -> str:
        """``{"traces": [{"task", "path"}, ...]}``: the traces a skill node was given."""
        return json.dumps({"traces": [{"task": task, "path": path} for task, path in records]},
                          indent=2) + "\n"
