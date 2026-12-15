"""The episode wallclock has a hard deadline that a hung predict() cannot block.

runner.py is a script: importing it parses argv, loads .env, and opens log
files. The test compiles _EpisodeWallclock out of the file instead.
"""
from __future__ import annotations

import ast
import logging
import os
import threading
import time
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[3] / "beagle" / "benchmarks" / "osworld_v2" / "runner.py"
LOGGER = "episode-hard-deadline-test"


def _wallclock_class():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_EpisodeWallclock"
    )
    namespace = {
        "os": os, "time": time, "threading": threading, "logger": logging.getLogger(LOGGER),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace["_EpisodeWallclock"]


_EpisodeWallclock = _wallclock_class()


class _Sleepy:
    """predict() sleeps for the next value in `sleeps`."""

    def __init__(self, *sleeps: float, error: Exception | None = None) -> None:
        self.sleeps = list(sleeps)
        self.error = error
        self.saved: list[tuple[str, str]] = []
        self.threads: list[str] = []

    def reset(self, *args, **kwargs):
        return None

    def predict(self, instruction, obs):
        self.threads.append(threading.current_thread().name)
        time.sleep(self.sleeps.pop(0) if self.sleeps else 0)
        if self.error is not None:
            raise self.error
        return "thought", ["pyautogui.click(1, 1)"]

    def _save_trace(self, status, reason):
        self.saved.append((status, reason))


def _wrap(inner, budget: float, grace: float):
    wrapper = _EpisodeWallclock(inner, budget)
    wrapper._HARD_GRACE_S = grace
    return wrapper


def test_predict_that_finishes_in_time_returns_its_result() -> None:
    inner = _Sleepy(0.0)
    wrapper = _wrap(inner, budget=5, grace=5)
    assert wrapper.predict("do it", {}) == ("thought", ["pyautogui.click(1, 1)"])
    assert inner.threads == ["episode-predict"]
    assert inner.saved == []


def test_exception_from_the_predict_thread_propagates() -> None:
    boom = ValueError("model said no")
    wrapper = _wrap(_Sleepy(0.0, error=boom), budget=5, grace=5)
    with pytest.raises(ValueError) as caught:
        wrapper.predict("do it", {})
    assert caught.value is boom


def test_hung_predict_hits_the_hard_deadline_and_grades(caplog) -> None:
    inner = _Sleepy(30.0)
    wrapper = _wrap(inner, budget=0.2, grace=0.3)
    caplog.set_level(logging.INFO, logger=LOGGER)
    started = time.monotonic()
    result = wrapper.predict("do it", {})
    waited = time.monotonic() - started
    assert result == ("hard_deadline", ["DONE"])
    assert 0.45 <= waited < 3.0
    assert inner.saved == [("done", "hard_deadline")]
    assert "episode hard deadline 0s exceeded; grading final state" in caplog.text


def test_deadline_counts_from_the_first_predict() -> None:
    # 0.6s spent in the first predict leaves 0.3s of the 0.9s deadline.
    inner = _Sleepy(0.6, 30.0)
    wrapper = _wrap(inner, budget=0.7, grace=0.2)
    assert wrapper.predict("do it", {})[1] == ["pyautogui.click(1, 1)"]
    started = time.monotonic()
    assert wrapper.predict("do it", {}) == ("hard_deadline", ["DONE"])
    assert time.monotonic() - started < 0.7


def test_reset_starts_a_new_deadline() -> None:
    inner = _Sleepy(0.4, 0.4)
    wrapper = _wrap(inner, budget=0.3, grace=0.3)
    assert wrapper.predict("do it", {})[0] == "thought"
    wrapper.reset()
    assert wrapper.predict("do it", {})[0] == "thought"


def test_no_budget_runs_predict_inline() -> None:
    inner = _Sleepy(0.0)
    wrapper = _wrap(inner, budget=0, grace=0.1)
    assert wrapper.predict("do it", {})[0] == "thought"
    assert inner.threads == [threading.current_thread().name]
