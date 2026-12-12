"""R32 (step_error_tolerance): a campaign step that raises is a failed step, not the end of the
campaign, until that many steps raise in a row. 0 (the default): the first raise propagates.

Ported from osworld-v2 (tests/unit/test_evolve_step_raises_1123.py); the fixed 3 there is the
field here."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from beagle.algorithms.darwinx import _launch


def _cfg(steps: int = 4, tolerance: int = 3):
    return SimpleNamespace(total_steps=steps, merge_every=0, step_error_tolerance=tolerance)


def _pipeline(fail: dict[int, BaseException], where: str):
    ran: list[int] = []
    count = {"n": 0}

    class P:
        def __init__(self, cfg):
            count["n"] += 1
            self.step = count["n"]
            if where == "init" and self.step in fail:
                raise fail[self.step]

        def run(self):
            if where == "run" and self.step in fail:
                raise fail[self.step]
            ran.append(self.step)
            return 0

    return P, ran


@pytest.mark.parametrize("where", ["init", "run"])
def test_a_raising_step_2_of_4_does_not_stop_steps_3_and_4(where) -> None:
    P, ran = _pipeline({2: RuntimeError("boom")}, where)
    lines: list[str] = []
    rc = _launch._evolve_steps(P, _cfg(4), None, log=lines.append)
    assert ran == [1, 3, 4] and rc == 0
    assert "[darwinx] step 2/4 raised RuntimeError('boom'); continuing" in lines


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(143)])
def test_keyboard_interrupt_and_system_exit_still_stop(exc) -> None:
    P, ran = _pipeline({2: exc}, "run")
    with pytest.raises(type(exc)):
        _launch._evolve_steps(P, _cfg(4), None, log=lambda *a: None)
    assert ran == [1]


def test_three_consecutive_raises_stop_the_campaign() -> None:
    P, ran = _pipeline({2: ValueError("a"), 3: ValueError("b"), 4: ValueError("c")}, "init")
    lines: list[str] = []
    rc = _launch._evolve_steps(P, _cfg(6), None, log=lines.append)
    assert ran == [1] and rc == 1
    assert any("3 consecutive steps raised; stopping the campaign at step 4/6" in x for x in lines)


def test_a_good_step_resets_the_count() -> None:
    P, ran = _pipeline({1: ValueError(), 2: ValueError(), 4: ValueError(), 5: ValueError()}, "run")
    rc = _launch._evolve_steps(P, _cfg(6), None, log=lambda *a: None)
    assert ran == [3, 6] and rc == 0


@pytest.mark.parametrize("cfg", [_cfg(4, 0), SimpleNamespace(total_steps=4, merge_every=0)])
def test_default_zero_reraises_the_first_raise(cfg) -> None:
    P, ran = _pipeline({2: RuntimeError("boom")}, "run")
    with pytest.raises(RuntimeError, match="boom"):
        _launch._evolve_steps(P, cfg, None, log=lambda *a: None)
    assert ran == [1]


def test_the_field_is_on_the_pipeline_config_with_default_zero() -> None:
    _launch.prepare_import_path()
    from evolve import pipeline
    assert pipeline.PipelineConfig.__dataclass_fields__["step_error_tolerance"].default == 0
