"""R22: runner stall watchdog, SIGTERM-safe EnvProcess, respawn, hard-deadline save.

Evidence: vanilla-chrome1 20a47507, 073__s4. predict() blocked in Page.evaluate from 00:15Z; the
other episodes were done at 01:29Z, the queue was empty, and the main process sat in p.join() on
EnvProcess-1 with nothing watching it. An external SIGTERM at 02:20:52 closed the VM without grading.

runner.py is a script (importing it parses argv), so its wiring is checked on the source and
_EpisodeWallclock is compiled out of the file, as in test_episode_hard_deadline_1121.
"""
from __future__ import annotations

import ast
import json
import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from beagle.benchmarks.osworld_v2 import stall_watchdog as sw

OSW = Path(__file__).resolve().parents[3] / "beagle" / "benchmarks" / "osworld_v2"
RUNNER = OSW / "runner.py"
SOURCE = RUNNER.read_text(encoding="utf-8")


# --- a. the watchdog ------------------------------------------------------------------------

class _Proc:
    def __init__(self, pid: int, alive: bool = True) -> None:
        self.pid, self.alive = pid, alive

    def is_alive(self) -> bool:
        return self.alive


def _episode(tmp_path: Path, name: str, *, idle_min: float, age_s: float, now: float) -> dict:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "eval.log").write_text("x")
    stamp = now - idle_min * 60
    for path in (directory, directory / "eval.log"):
        os.utime(path, (stamp, stamp))
    return {"dir": str(directory), "task": name, "started": now - age_s, "vm": f"i-{name}"}


def _watchdog(tmp_path, sent, now, **kw):
    return sw.Watchdog(str(tmp_path), stall_s=20 * 60, max_age_s=7200 + 600,
                       kill=lambda pid, sig: sent.append((pid, sig)), clock=lambda: now[0], **kw)


def test_idle_episode_gets_sigterm_and_a_recorded_event(tmp_path) -> None:
    now = [time.time()]
    state = {11: _episode(tmp_path, "073__s4", idle_min=21, age_s=1800, now=now[0])}
    sent: list = []
    events = _watchdog(tmp_path, sent, now).tick([_Proc(11)], state)
    assert sent == [(11, signal.SIGTERM)]
    assert events[0]["reason"] == "idle" and events[0]["task"] == "073__s4"
    signal_file = json.loads((tmp_path / "073__s4" / sw.STALL_SIGNAL).read_text())
    assert signal_file["reason"] == "idle" and signal_file["idle_s"] >= 21 * 60
    rows = [json.loads(x) for x in (tmp_path / sw.EVENTS).read_text().splitlines()]
    assert [r["event"] for r in rows] == ["sigterm"]


def test_episode_past_wallclock_plus_grace_gets_sigterm(tmp_path) -> None:
    now = [time.time()]
    state = {12: _episode(tmp_path, "072__s1", idle_min=1, age_s=7200 + 601, now=now[0])}
    sent: list = []
    events = _watchdog(tmp_path, sent, now).tick([_Proc(12)], state)
    assert sent == [(12, signal.SIGTERM)] and events[0]["reason"] == "age"


def test_healthy_idle_between_episodes_and_dead_processes_are_left_alone(tmp_path) -> None:
    now = [time.time()]
    state = {
        13: _episode(tmp_path, "043__s2", idle_min=5, age_s=3000, now=now[0]),
        14: _episode(tmp_path, "075__s3", idle_min=60, age_s=9000, now=now[0]),
    }
    sent: list = []
    # 15 has no episode in progress; 14 has already exited.
    assert _watchdog(tmp_path, sent, now).tick([_Proc(13), _Proc(14, alive=False), _Proc(15)], state) == []
    assert sent == []


def test_one_sigterm_then_sigkill_if_it_does_not_exit(tmp_path) -> None:
    now = [time.time()]
    state = {16: _episode(tmp_path, "069__s0", idle_min=30, age_s=2000, now=now[0])}
    sent: list = []
    dog = _watchdog(tmp_path, sent, now, kill_after_s=900)
    dog.tick([_Proc(16)], state)
    now[0] += 300
    dog.tick([_Proc(16)], state)
    assert sent == [(16, signal.SIGTERM)]
    now[0] += 700
    events = dog.tick([_Proc(16)], state)
    assert sent[-1] == (16, signal.SIGKILL)
    assert events[0]["event"] == "sigkill" and events[0]["vm"] == "i-069__s0"
    now[0] += 900
    dog.tick([_Proc(16)], state)
    assert len(sent) == 2


def test_disabled_watchdog_does_nothing(tmp_path) -> None:
    sent: list = []
    dog = sw.Watchdog(str(tmp_path), stall_s=0, max_age_s=0, kill=lambda *a: sent.append(a))
    now = time.time()
    assert dog.tick([_Proc(1)], {1: _episode(tmp_path, "001__s0", idle_min=99, age_s=99999, now=now)}) == []
    assert sent == []


def test_main_loop_watches_during_and_after_the_queue() -> None:
    main = SOURCE[SOURCE.index("def test(args"):SOURCE.index("def get_unfinished")]
    queue_loop = main[main.index("while True:"):main.index("if task_queue.empty():")]
    assert "watchdog.tick(processes, episode_state)" in queue_loop
    after = main[main.index("if task_queue.empty():"):main.index("for p in processes:\n                p.join()")]
    assert "while any(p.is_alive() for p in processes):" in after
    assert "watchdog.tick(processes, episode_state)" in after
    assert "episode_state = manager.dict()" in main


# --- b. the EnvProcess SIGTERM handler ------------------------------------------------------

_CHILD = textwrap.dedent('''
    import json, signal, sys, threading, time
    sys.path.insert(0, {osw!r})
    import stall_watchdog

    def persist(result, directory, scores):
        score = float(result)
        open(directory + "/result.txt", "w").write(f"{{score}}\\n")
        return score

    class Env:
        def evaluate(self):
            if {hang!r}:
                time.sleep(3600)
            return 0.5

    episode = {{"env": Env(), "dir": {dir!r}, "scores": None, "task": "073__s4", "started": time.time()}}

    def on_term(signum, frame):
        def infra(directory, kind, error):
            open(directory + "/infra.json", "w").write(json.dumps({{"kind": kind}}))
        stall_watchdog.grade_on_sigterm(episode, persist=persist, evaluate_timeout_s=1.0, infra_marker=infra)
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_term)
    stuck = threading.Thread(target=threading.Event().wait, daemon=True)   # Page.evaluate
    stuck.start()
    print("ready", flush=True)
    stuck.join()                                                           # the runner's join
''')


def _run_child(tmp_path: Path, *, hang: bool) -> tuple[subprocess.Popen, Path]:
    directory = tmp_path / "073__s4"
    directory.mkdir()
    (directory / sw.STALL_SIGNAL).write_text(json.dumps({"reason": "idle", "idle_s": 1260, "age_s": 3700}))
    proc = subprocess.Popen([sys.executable, "-c", _CHILD.format(osw=str(OSW), hang=hang, dir=str(directory))],
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    return proc, directory


def test_sigterm_grades_the_stuck_episode_and_exits(tmp_path) -> None:
    _proc, directory = _run_child(tmp_path, hang=False)
    assert (directory / "result.txt").read_text().strip() == "0.5"
    marker = json.loads((directory / sw.MARKER).read_text())
    assert marker["graded"] is True and marker["score"] == 0.5
    assert marker["reason"] == "idle" and marker["idle_s"] == 1260
    assert not (directory / "infra.json").exists()


def test_sigterm_with_a_hung_evaluate_records_infra_not_a_zero(tmp_path) -> None:
    _proc, directory = _run_child(tmp_path, hang=True)
    assert not (directory / "result.txt").exists()
    marker = json.loads((directory / sw.MARKER).read_text())
    assert marker["graded"] is False and "did not finish" in marker["error"]
    assert json.loads((directory / "infra.json").read_text())["kind"] == "stall-ungraded"


def test_an_already_scored_episode_is_not_regraded(tmp_path) -> None:
    (tmp_path / "result.txt").write_text("1.0\n")
    calls = []
    out = sw.grade_on_sigterm({"env": None, "dir": str(tmp_path)}, persist=lambda *a: calls.append(a))
    assert out["graded"] is False and calls == []


def test_runner_installs_the_handler_and_shares_the_episode() -> None:
    body = SOURCE[SOURCE.index("def run_env_tasks"):SOURCE.index("def signal_handler")]
    assert "signal.signal(signal.SIGTERM, _on_sigterm)" in body
    assert "stall_watchdog.grade_on_sigterm(" in body
    assert "persist=lib_run_single._persist_evaluation_result" in body
    assert "episode_state[os.getpid()] = {" in body
    assert "episode_state.pop(os.getpid(), None)" in body


# --- c. respawn -----------------------------------------------------------------------------

def test_respawned_envprocess_keeps_the_queue_and_the_watchdog_state() -> None:
    main = SOURCE[SOURCE.index("def test(args"):SOURCE.index("def get_unfinished")]
    spawns = main.count("args=(task_queue, args, shared_scores, requeue_counts, episode_state)")
    assert spawns == 2   # the first start and the restart of a dead EnvProcess
    assert 'logger.warning(f"Process {p.name} died, restarting...")' in main


# --- d. the hard deadline -------------------------------------------------------------------

def _wallclock_class():
    tree = ast.parse(SOURCE)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_EpisodeWallclock")
    namespace = {"os": os, "time": time, "threading": threading, "logger": logging.getLogger("r22")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace["_EpisodeWallclock"]


class _Hung:
    def __init__(self, save_blocks: bool = False) -> None:
        self.release = threading.Event()
        self.save_blocks = save_blocks
        self.saved = []

    def reset(self, *a, **k):
        return None

    def predict(self, instruction, obs):
        self.release.wait()           # the first predict hangs internally
        return "late", ["DONE"]

    def _save_trace(self, status, reason):
        self.saved.append(reason)
        if self.save_blocks:
            self.release.wait()       # the save needs what the hung predict holds


def _call_with_limit(fn, limit: float):
    box = {}
    worker = threading.Thread(target=lambda: box.setdefault("out", fn()), daemon=True)
    worker.start()
    worker.join(limit)
    return box.get("out", "STILL BLOCKED")


@pytest.mark.parametrize("save_blocks", [False, True])
def test_first_predict_hanging_past_budget_plus_grace_returns_hard_deadline(save_blocks) -> None:
    cls = _wallclock_class()
    inner = _Hung(save_blocks=save_blocks)
    wrapper = cls(inner, 0.3)
    wrapper._HARD_GRACE_S = 0.2
    wrapper._SAVE_TIMEOUT_S = 0.3
    try:
        assert _call_with_limit(lambda: wrapper.predict("go", {}), 5.0) == ("hard_deadline", ["DONE"])
        assert inner.saved == ["hard_deadline"]
    finally:
        inner.release.set()


# --- e. INFRA stats -------------------------------------------------------------------------

def test_stall_counts_per_task(tmp_path) -> None:
    rows = [
        {"event": "sigterm", "task": "073__s4"}, {"event": "sigkill", "task": "073__s4"},
        {"event": "sigterm", "task": "073__s4"}, {"event": "sigterm", "task": "043__s1"},
    ]
    (tmp_path / sw.EVENTS).write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    assert sw.stall_counts(str(tmp_path)) == {"073__s4": 2, "043__s1": 1}
    assert sw.stall_counts(str(tmp_path / "none")) == {}


def test_harness_writes_stall_counts_after_the_runner(tmp_path) -> None:
    from beagle.benchmarks.osworld_v2 import write_stall_counts
    (tmp_path / sw.EVENTS).write_text(json.dumps({"event": "sigterm", "task": "073__s4"}) + "\n")
    assert write_stall_counts(tmp_path) == {"073__s4": 1}
    assert json.loads((tmp_path / "stall_counts.json").read_text()) == {"073__s4": 1}
    init = (OSW / "__init__.py").read_text(encoding="utf-8")
    assert init.index("write_stall_counts(native)") < init.index("result = _outcome(task, native)")
