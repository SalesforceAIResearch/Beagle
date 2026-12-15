"""``EvolveHooks.after_eval``: DarwinX calls it after the evals it owns, only when the benchmark
overrides it (osworld-v2's ``_drop_intermediate_pngs`` / ``_log_canary_skills`` points)."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from beagle.benchmarks.base import EvolveHooks
from tests.unit import task_mean_support as s

pipeline = s.pipeline


class _Recording(EvolveHooks):
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.fail = fail

    def after_eval(self, job_dir, **ctx):
        self.calls.append((str(job_dir), dict(ctx)))
        if self.fail:
            raise RuntimeError("boom")


def _pipe(hooks, tmp_path: Path):
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = logging.getLogger("after-eval-test")
    p._hooks = hooks
    p.parent_node = SimpleNamespace(job_log_path=str(tmp_path / "parent_job"))
    p.iterations = [SimpleNamespace(mini_eval_job_dir=str(tmp_path / "mini1")),
                    SimpleNamespace(mini_eval_job_dir=None),
                    SimpleNamespace(mini_eval_job_dir=str(tmp_path / "mini3"))]
    return p


def test_default_after_eval_is_a_noop(tmp_path) -> None:
    assert EvolveHooks().after_eval(tmp_path, stage="adjudicated") is None


def test_default_hooks_are_never_called(tmp_path, monkeypatch) -> None:
    p = _pipe(EvolveHooks(), tmp_path)
    monkeypatch.setattr(EvolveHooks, "after_eval", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    # _hook_on compares against the patched default: still the default, so nothing is called.
    p._after_eval("adjudicated")
    p._after_eval("mini_eval", tmp_path / "mini1", canary_tasks=["c"])


def test_adjudicated_walks_the_parent_job_and_every_mini_eval_job(tmp_path) -> None:
    hooks = _Recording()
    _pipe(hooks, tmp_path)._after_eval("adjudicated")
    assert hooks.calls == [(str(tmp_path / "parent_job"), {"stage": "adjudicated"}),
                           (str(tmp_path / "mini1"), {"stage": "adjudicated"}),
                           (str(tmp_path / "mini3"), {"stage": "adjudicated"})]


def test_mini_eval_names_its_job_and_canaries(tmp_path) -> None:
    hooks = _Recording()
    _pipe(hooks, tmp_path)._after_eval("mini_eval", tmp_path / "mini9", canary_tasks=["c1", "c2"])
    assert hooks.calls == [(str(tmp_path / "mini9"), {"stage": "mini_eval", "canary_tasks": ["c1", "c2"]})]


def test_a_raising_hook_is_logged_not_raised(tmp_path, caplog) -> None:
    hooks = _Recording(fail=True)
    with caplog.at_level(logging.WARNING):
        _pipe(hooks, tmp_path)._after_eval("adjudicated")
    assert len(hooks.calls) == 3 and "after_eval(adjudicated" in caplog.text


def test_call_sites() -> None:
    import inspect
    src = inspect.getsource(pipeline.SelfEvolvePipeline)
    assert src.count('self._after_eval("adjudicated")') == 3          # baseline, layer2 reject, done
    assert 'self._after_eval("mini_eval", outcome.mini_eval_job_dir, canary_tasks=list(canary))' in src
    done = inspect.getsource(pipeline.SelfEvolvePipeline._mark_done)
    assert 'self._after_eval("adjudicated")' in done
