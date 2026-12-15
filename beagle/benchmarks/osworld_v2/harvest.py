"""Harvest passing episodes into the teacher index (R26).

After every eval job (baseline, mini-eval, final, held-out: all of them end in
``OSWorldV2Harness.rollout``) each episode with result > 0.99 is appended to
``harvest.tsv`` beside the curated corpus index. By hand, over any result dir (a v21 arm)::

    python -m beagle.benchmarks.osworld_v2.harvest RESULT_DIR --index PATH [--run-dir DIR]

Row: task, related_apps (the task file's raw tokens), run_dir, sample, score, evolvee_sha,
date, traj, instruction, screenshots. Dedup on (task, run_dir, sample). Only the traj, the
instruction and the screenshot paths are referenced; eval.log and result.json are never read
or named. Who may use a row (not claimed, same app) is decided when a node selects teachers,
by that node's rules, not here.
"""
from __future__ import annotations

import argparse
import fcntl
import re
import time
from pathlib import Path
from typing import Callable, Iterable

HARVEST_NAME = "harvest.tsv"
COLUMNS = ("task", "related_apps", "run_dir", "sample", "score", "evolvee_sha", "date",
           "traj", "instruction", "screenshots")
PASS_ABOVE = 0.99
#: The harness label of a harvested row in corpus_rows(): our own evolvee's episode.
HARVEST_HARNESS = "harvest"
_FORBIDDEN = ("eval.log", "result.json")


def _cell(value) -> str:
    return re.sub(r"\s+", " ", str(value if value is not None else "")).strip()


def _evolvee_sha(run_dir: Path) -> str:
    for path in (run_dir / "native" / "evolvee_checkout.txt", run_dir / "evolvee_checkout.txt"):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        match = re.search(r"HEAD=([0-9a-f]{7,40})", text)
        if match:
            return match.group(1)
    return ""


_TASK_DATA_RE = re.compile(r"\.local/share/task[^/\s\"']*data")
#: Markers of an episode that is not a clean measurement: infra (unmeasured), an agent crash,
#: and an R22 stall grading.
VOID_MARKERS = ("infra.json", "crash.json", "hard_deadline.json")


def void_reason(directory: Path, *, markers: tuple[str, ...] = VOID_MARKERS) -> str | None:
    """Why an episode may not be used as a trace, or None.

    Any trace touching ``.local/share/task*data`` on the guest is void (CLAUDE.md), and so is an
    episode with one of ``markers``.
    """
    directory = Path(directory)
    for name in markers:
        if (directory / name).exists():
            return name
    for name in ("traj.jsonl", "harness_trace.json"):
        path = directory / name
        try:
            if path.is_file() and _TASK_DATA_RE.search(path.read_text(encoding="utf-8", errors="replace")):
                return "task_data"
        except OSError:
            return f"unreadable {name}"
    return None


def episodes(result_dir: Path) -> Iterable[tuple[str, str, float, Path]]:
    """(task, sample, score, episode_dir) for every episode with a readable result.txt."""
    for result in sorted(Path(result_dir).rglob("result.txt")):
        directory = result.parent
        try:
            score = float(result.read_text(encoding="utf-8").strip().split()[0])
        except (OSError, ValueError, IndexError):
            continue
        sample = directory.name
        task = sample.split("__s", 1)[0]
        if not re.fullmatch(r"\d{3}", task):
            continue
        yield task, sample, score, directory


def read_index(path: Path) -> list[dict[str, str]]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        if not line.strip() or line.startswith("task\t"):
            continue
        parts = line.split("\t")
        rows.append(dict(zip(COLUMNS, parts + [""] * (len(COLUMNS) - len(parts)))))
    return rows


def harvest(result_dir: Path, *, index: Path, run_dir: Path | None = None,
            apps_of: Callable[[str], list[str]] | None = None,
            instruction_of: Callable[[str], str] | None = None,
            today: str | None = None) -> list[dict[str, str]]:
    """Append the passing episodes under ``result_dir`` to ``index``; return the new rows."""
    from beagle.benchmarks.osworld_v2 import edit_lint

    result_dir = Path(result_dir)
    run_dir = Path(run_dir) if run_dir is not None else (
        result_dir.parent if result_dir.name == "native" else result_dir)
    apps_of = apps_of or edit_lint.related_apps
    instruction_of = instruction_of or edit_lint._task_instruction
    date = today or time.strftime("%Y-%m-%d", time.gmtime())
    sha = _evolvee_sha(run_dir)
    index = Path(index)
    index.parent.mkdir(parents=True, exist_ok=True)
    added: list[dict[str, str]] = []
    with open(index, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)     # campaigns harvest concurrently
        handle.seek(0)
        known = {(r["task"], r["run_dir"], r["sample"]) for r in read_index(index)}
        if handle.tell() == 0 and not handle.read(1):
            handle.write("\t".join(COLUMNS) + "\n")
        handle.seek(0, 2)
        for task, sample, score, directory in episodes(result_dir):
            if score <= PASS_ABOVE:
                continue
            key = (task, str(run_dir), sample)
            if key in known:
                continue
            traj = directory / "traj.jsonl"
            if not traj.is_file() or void_reason(directory):
                continue
            row = {
                "task": task,
                "related_apps": ",".join(apps_of(task) or []),
                "run_dir": str(run_dir),
                "sample": sample,
                "score": f"{score:g}",
                "evolvee_sha": sha,
                "date": date,
                "traj": str(traj),
                "instruction": _cell(instruction_of(task)),
                "screenshots": str(directory / "step_*.png") if any(directory.glob("step_*.png")) else "",
            }
            if any(bad in value for value in row.values() for bad in _FORBIDDEN):
                continue
            handle.write("\t".join(_cell(row[c]) for c in COLUMNS) + "\n")
            known.add(key)
            added.append(row)
        handle.flush()
    return added


def harvest_rows(index: Path) -> list[tuple]:
    """Index rows in corpus_rows() shape: (task, harness, score, traj, memory_hit, provenance)."""
    out = []
    for row in read_index(index):
        try:
            score = float(row["score"])
        except ValueError:
            continue
        if not row["traj"]:
            continue
        out.append((row["task"], HARVEST_HARNESS, score, Path(row["traj"]), "", "self"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("result_dir", type=Path)
    ap.add_argument("--index", type=Path, required=True,
                    help="harvest.tsv beside the teacher corpus index (teacher_corpus)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="run dir recorded in the index (default: the result dir, or its parent for native/)")
    args = ap.parse_args(argv)
    rows = harvest(args.result_dir, index=args.index, run_dir=args.run_dir)
    print(f"harvested {len(rows)} passing episode(s) into {args.index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
