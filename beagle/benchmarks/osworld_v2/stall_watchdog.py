"""Stall watchdog for the OSWorld-V2 runner (R22). Stdlib only; runner.py imports it by name.

The runner's main process calls :meth:`Watchdog.tick` every few seconds, during the task queue
and after it drains. An EnvProcess whose current episode dir has had no write for ``stall_s``,
or whose episode is older than ``max_age_s`` (wallclock + grace), gets SIGTERM. Its handler
(:func:`grade_on_sigterm`) grades the VM as it stands through ``env.evaluate()`` in a helper
thread with a timeout, writes ``result.txt`` (the frozen tree's own persist function) and a
``hard_deadline.json`` marker, and the runner then tears the VM down and exits. The main
process respawns an EnvProcess while tasks remain.

Every event is a row in ``<result_dir>/stall_events.jsonl``; :func:`stall_counts` gives the
per-task count for the run's INFRA stats. An episode that cannot be graded in time gets an
``infra.json`` (kind ``stall-ungraded``): no score, not a zero.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("stall_watchdog")

STALL_SIGNAL = "stall_signal.json"   # written by the main process before SIGTERM
MARKER = "hard_deadline.json"        # written by the EnvProcess handler
INFRA = "infra.json"                  # episode_infra's marker: the episode is unmeasured
EVENTS = "stall_events.jsonl"        # one row per event, in the run's result dir


def newest_write(directory: str | None) -> float | None:
    """Newest mtime under ``directory`` (the dir itself included), or None when absent."""
    if not directory or not os.path.isdir(directory):
        return None
    newest = os.stat(directory).st_mtime
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                newest = max(newest, os.stat(os.path.join(root, name)).st_mtime)
            except OSError:
                continue
    return newest


def stall_reason(state: dict, now: float, *, stall_s: float, max_age_s: float) -> dict | None:
    """``{"reason": "idle"|"age", "idle_s", "age_s"}`` when the episode must be stopped."""
    started = float(state.get("started") or now)
    age = now - started
    last = newest_write(state.get("dir"))
    idle = (now - last) if last is not None else 0.0
    if stall_s > 0 and idle > stall_s:
        return {"reason": "idle", "idle_s": round(idle), "age_s": round(age)}
    if max_age_s > 0 and age > max_age_s:
        return {"reason": "age", "idle_s": round(idle), "age_s": round(age)}
    return None


def _append(path: str, row: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
    except OSError as exc:
        logger.error("stall event not recorded: %s", exc)


class Watchdog:
    """Main-process side. ``kill`` and ``clock`` are injectable for tests."""

    def __init__(self, result_dir: str, *, stall_s: float, max_age_s: float,
                 kill_after_s: float = 900.0, kill: Callable[[int, int], None] = os.kill,
                 clock: Callable[[], float] = time.time) -> None:
        self.result_dir = result_dir
        self.stall_s = float(stall_s)
        self.max_age_s = float(max_age_s)
        self.kill_after_s = float(kill_after_s)
        self._kill = kill
        self._clock = clock
        self._signalled: dict[int, tuple[float, dict]] = {}

    @property
    def enabled(self) -> bool:
        return self.stall_s > 0 or self.max_age_s > 0

    def tick(self, processes, episode_state) -> list[dict]:
        """Signal stalled EnvProcesses; returns the events recorded this tick."""
        if not self.enabled:
            return []
        now = self._clock()
        events: list[dict] = []
        for proc in list(processes):
            pid = getattr(proc, "pid", None)
            if pid is None or not proc.is_alive():
                self._signalled.pop(pid, None)
                continue
            try:
                state = dict(episode_state.get(pid) or {})
            except Exception:  # noqa: BLE001 — a dead manager must not stop the loop
                state = {}
            if not state:
                continue
            if pid in self._signalled:
                sent, first = self._signalled[pid]
                if now - sent > self.kill_after_s and not first.get("sigkill"):
                    first["sigkill"] = True
                    row = dict(first, event="sigkill", at=now, vm=state.get("vm"))
                    logger.error("EnvProcess %s did not exit %.0fs after SIGTERM; SIGKILL "
                                 "(VM %s may be left running)", pid, now - sent, state.get("vm"))
                    _append(os.path.join(self.result_dir, EVENTS), row)
                    events.append(row)
                    self._send(pid, signal.SIGKILL)
                continue
            why = stall_reason(state, now, stall_s=self.stall_s, max_age_s=self.max_age_s)
            if why is None:
                continue
            row = {"event": "sigterm", "at": now, "pid": pid, "task": state.get("task"),
                   "dir": state.get("dir"), "vm": state.get("vm"), **why}
            logger.warning("stall watchdog: EnvProcess %s task %s %s (idle %ss, age %ss); SIGTERM",
                           pid, state.get("task"), why["reason"], why["idle_s"], why["age_s"])
            if state.get("dir"):
                try:
                    with open(os.path.join(state["dir"], STALL_SIGNAL), "w", encoding="utf-8") as fh:
                        json.dump(row, fh)
                except OSError:
                    pass
            _append(os.path.join(self.result_dir, EVENTS), row)
            events.append(row)
            self._signalled[pid] = (now, row)
            self._send(pid, signal.SIGTERM)
        return events

    def _send(self, pid: int, sig: int) -> None:
        try:
            self._kill(pid, sig)
        except OSError as exc:
            logger.error("signal %s to %s failed: %s", sig, pid, exc)


def grade_on_sigterm(episode: dict, *, persist: Callable[..., Any], evaluate_timeout_s: float = 600.0,
                     infra_marker: Callable[[str, str, BaseException], None] | None = None,
                     clock: Callable[[], float] = time.time) -> dict:
    """EnvProcess side: grade the in-progress episode, write result.txt and the marker.

    ``episode``: ``env``, ``dir``, ``scores``, ``task``, ``started``. ``persist`` is the frozen
    tree's ``_persist_evaluation_result(result, dir, scores)``. Returns the marker payload.
    """
    directory = episode.get("dir")
    if not directory:
        return {}
    if os.path.exists(os.path.join(directory, "result.txt")):
        return {"graded": False, "skipped": "already scored"}
    if os.path.exists(os.path.join(directory, INFRA)):
        # R38 (b): the episode already ended as infra; grading now would put a score beside it.
        return {"graded": False, "skipped": "already infra"}
    signal_path = os.path.join(directory, STALL_SIGNAL)
    cause: dict = {"reason": "sigterm"}
    try:
        with open(signal_path, encoding="utf-8") as fh:
            cause = dict(json.load(fh))
    except (OSError, ValueError):
        pass
    box: dict = {}
    lock = threading.Lock()

    def run() -> None:
        try:
            result = episode["env"].evaluate()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"
            return
        with lock:
            if box.get("abandoned"):
                # R38 (a): evaluate finished after the timeout; the episode is already
                # stall-ungraded infra, so no result.txt may appear beside infra.json.
                return
            try:
                box["score"] = persist(result, directory, episode.get("scores"))
            except BaseException as exc:  # noqa: BLE001
                box["error"] = f"{type(exc).__name__}: {exc}"

    grader = threading.Thread(target=run, name="stall-evaluate", daemon=True)
    grader.start()
    grader.join(evaluate_timeout_s)
    with lock:
        if "score" not in box and "error" not in box:
            box["abandoned"] = True
    now = clock()
    marker = {
        "reason": cause.get("reason", "sigterm"),
        "idle_s": cause.get("idle_s"),
        "age_s": cause.get("age_s", round(now - float(episode.get("started") or now))),
        "task": episode.get("task"),
        "graded": "score" in box,
        "score": box.get("score"),
        "error": box.get("error") or (None if "score" in box or not box.get("abandoned")
                                      else f"evaluate did not finish in {evaluate_timeout_s:.0f}s"),
        "at": now,
    }
    with open(os.path.join(directory, MARKER), "w", encoding="utf-8") as fh:
        json.dump(marker, fh, default=str)
    if not marker["graded"] and infra_marker is not None:
        try:
            infra_marker(directory, "stall-ungraded", RuntimeError(marker["error"] or "not graded"))
        except Exception:  # noqa: BLE001
            logger.error("stall-ungraded infra marker not written")
    return marker


def stall_counts(result_dir: str) -> dict[str, int]:
    """Per-task SIGTERM stall events of a run (``stall_events.jsonl``)."""
    counts: dict[str, int] = {}
    try:
        with open(os.path.join(result_dir, EVENTS), encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("event") == "sigterm" and row.get("task"):
                    counts[str(row["task"])] = counts.get(str(row["task"]), 0) + 1
    except OSError:
        return {}
    return counts
