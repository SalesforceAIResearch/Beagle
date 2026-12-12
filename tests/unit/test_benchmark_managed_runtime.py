"""Runtime kind ``benchmark-managed``: the benchmark's own runner owns its environments.

``build_runtime`` returns a NoOpContainerRuntime; the DarwinX eval seam accepts the kind, emits it
in the runner's runtime block and skips the docker-bridge proxy relay (there is no docker bridge).
The existing kinds are unchanged.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from beagle.algorithms.darwinx import _launch
from beagle.rollout.runtime.config import NoOpContainerRuntime, RuntimeConfig, build_runtime
from beagle.rollout.runtime.protocol import ContainerRuntime
from beagle.rollout.runtime.runtime import ExecResult, LocalDockerRuntime


def _cbe():
    _launch.prepare_import_path()
    from evolve import codingbench_eval
    return codingbench_eval


def test_build_runtime_returns_the_noop_runtime() -> None:
    rt = build_runtime(RuntimeConfig(kind="benchmark-managed"))
    assert isinstance(rt, NoOpContainerRuntime)
    assert isinstance(rt, ContainerRuntime)
    h = rt.acquire(image="fx-image", env={"A": "1"}, resources=None, acquire_timeout=5)
    assert h == {"kind": "benchmark-managed", "image": "fx-image"}
    assert rt.destroy(h) is None
    assert rt.destroy(h) is None  # idempotent


def test_noop_runtime_reports_a_command_as_not_run() -> None:
    rt = NoOpContainerRuntime()
    r = rt.exec(rt.acquire(image="x"), ["echo", "hi"], timeout=5)  # never raises (protocol)
    assert isinstance(r, ExecResult)
    assert (r.returncode, r.stdout, r.ok) == (127, "", False)
    assert "benchmark-managed" in r.stderr and "echo" in r.stderr


def test_existing_kinds_unchanged() -> None:
    assert isinstance(build_runtime(RuntimeConfig()), LocalDockerRuntime)
    with pytest.raises(ValueError, match="unknown runtime kind 'remote-vm'"):
        build_runtime(RuntimeConfig(kind="remote-vm"))


def test_eval_seam_accepts_the_kind(monkeypatch) -> None:
    cbe = _cbe()
    monkeypatch.delenv(cbe._RUNTIME_ENV, raising=False)
    assert "benchmark-managed" in cbe._VALID_RUNTIME_KINDS
    assert cbe._resolve_runtime_kwargs({"kind": "benchmark-managed"}) == {
        "runtime_kind": "benchmark-managed"}
    cfg = dataclasses.replace(cbe.CodingBenchEvalConfig(), runtime_kind="benchmark-managed")
    assert cbe._build_runtime_block(cfg) == {"kind": "benchmark-managed"}
    with pytest.raises(ValueError, match="unknown eval runtime"):
        cbe._resolve_runtime_kwargs({"kind": "remote-vm"})


class _Stop(Exception):
    pass


@pytest.mark.parametrize("kind,relays", [("benchmark-managed", 0), ("local", 1)])
def test_relay_skipped_only_for_benchmark_managed(monkeypatch, tmp_path: Path, kind, relays) -> None:
    cbe = _cbe()
    calls: list[str] = []
    monkeypatch.setattr(cbe, "_maybe_inject_candidate_commit",
                        lambda *, cwd, job_name, cb_cfg: (cb_cfg, None))

    def _relay(env, *, url_env):
        calls.append(url_env)
    monkeypatch.setattr(cbe, "_prepare_express_proxy_relay", _relay)

    def _stop(**kwargs):
        raise _Stop
    monkeypatch.setattr(cbe, "build_codingbench_config", _stop)
    cfg = dataclasses.replace(cbe.CodingBenchEvalConfig(), runtime_kind=kind,
                              results_root=str(tmp_path))
    with pytest.raises(_Stop):
        cbe._run(subset="fx", task_names=["t-1"], job_name="fx", extra_env={},
                 tee_log_path=None, cb_cfg=cfg)
    assert len(calls) == relays
