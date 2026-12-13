"""Per-sample scores of an OSWorld-V2 eval job, read from the native episode dirs.

An episode dir is ``<task>`` or ``<task>__s<k>`` and holds ``result.txt`` (the score on its first
token), or, for an infra failure the rollout voided, ``result.txt.void`` plus ``infra.json``. An
agent crash is a measured 0.0 with a ``crash.json`` beside it. When the same episode appears twice
(a ``tasks/`` copy and another), the ``tasks/`` copy wins.

These were osworld-v2's ``gate_units.scores_for`` / ``scores_from_job`` (``_grouped``); DarwinX
core now reads scores only through ``EvolveHooks.sample_scores``, which
:class:`~beagle.benchmarks.osworld_v2.hooks.OSWorldEvolveHooks` answers from here.
"""
from __future__ import annotations

from pathlib import Path

PASS_ABOVE = 0.99


def base_task(name: str) -> str:
    """The task an episode dir belongs to: ``<task>__s<k>`` -> ``<task>``."""
    return str(name).split("__s", 1)[0]


def _read_score(path: Path) -> float | None:
    try:
        return float(path.read_text(encoding="utf-8").strip().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _episodes(job_dir) -> dict[str, Path]:
    """sample name -> episode dir, for every dir under ``job_dir`` holding ``result.txt`` or
    ``result.txt.void``; a ``/tasks/`` copy wins over one elsewhere."""
    root = Path(job_dir) if job_dir else None
    if root is None or not root.is_dir():
        return {}
    found: dict[str, Path] = {}
    for name in ("result.txt", "result.txt.void"):
        for path in sorted(root.rglob(name)):
            folder = path.parent
            if "/tasks/" in folder.as_posix() + "/":
                found[folder.name] = folder
            else:
                found.setdefault(folder.name, folder)
    return found


def _grouped(job_dir) -> dict[str, dict[str, float]]:
    """task -> {sample name: score}, scored samples only."""
    grouped: dict[str, dict[str, float]] = {}
    for name, folder in sorted(_episodes(job_dir).items()):
        value = _read_score(folder / "result.txt")
        if value is not None:
            grouped.setdefault(base_task(name), {})[name] = value
    return grouped


def scores_for(job_dir, task: str) -> list[float]:
    """Raw ``result.txt`` scores for one task. Empty when the task was not drawn."""
    return list((_grouped(job_dir).get(str(task)) or {}).values())


def scores_from_job(job_dir) -> dict[str, list[float]]:
    """task -> raw ``result.txt`` scores, for every task the job drew."""
    return {task: list(chosen.values()) for task, chosen in _grouped(job_dir).items() if chosen}


def _void_kind(folder: Path) -> str | None:
    """Why the episode does not count: the ``infra.json`` kind of a voided episode, else None."""
    from beagle.benchmarks.osworld_v2.episode_infra import read_infra_error
    if (folder / "result.txt").is_file():
        return None
    text = read_infra_error(folder)
    if text:
        return text.removeprefix("INFRA:").strip() or "infra"
    return "infra" if (folder / "result.txt.void").is_file() else None


def sample_rows(job_dir) -> dict[str, list[dict]]:
    """task -> one dict per episode (``EvolveHooks.sample_scores(samples=True)``): ``sample``,
    ``score`` (None when voided), ``trace`` (its ``traj.jsonl``), ``void`` (the infra kind),
    ``crash`` (``crash.json`` beside a measured score) and ``signals`` (R69 display-only
    signals from its eval.log, e.g. ``vm-connection``; never a void)."""
    from beagle.benchmarks.osworld_v2.episode_infra import display_signals
    out: dict[str, list[dict]] = {}
    for name, folder in sorted(_episodes(job_dir).items()):
        void = _void_kind(folder)
        score = None if void else _read_score(folder / "result.txt")
        if score is None and not void:
            continue
        out.setdefault(base_task(name), []).append({
            "sample": name, "score": score, "trace": str(folder / "traj.jsonl"),
            "void": void, "crash": (folder / "crash.json").is_file() and score is not None,
            "signals": display_signals(folder),
        })
    return out


__all__ = ["PASS_ABOVE", "base_task", "sample_rows", "scores_for", "scores_from_job"]
