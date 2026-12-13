"""The pipeline's hooks channel: SelfEvolvePipeline resolves the benchmark's EvolveHooks once, from
the campaign YAML's benchmark.name. Anything unresolved gives the no-op defaults and a warning that
names the reason; under gate_basis: task_mean (which needs sample_scores) it raises instead."""
from __future__ import annotations

import pytest

from beagle.benchmarks import registry
from beagle.benchmarks.base import EvolveHooks
from tests.unit import task_mean_support as s

pipeline = s.pipeline


def test_named_benchmark_gives_its_hooks(tmp_path, monkeypatch) -> None:
    class Marked(EvolveHooks):
        pass

    name = registry.available()[0]
    cls = registry.BENCHMARKS.get(name)
    monkeypatch.setattr(cls, "evolve_hooks", lambda self: Marked())
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"benchmark:\n  name: {name}\n")
    hooks, reason = pipeline._resolve_evolve_hooks(cfg)
    assert isinstance(hooks, Marked) and reason is None


def test_unresolved_benchmark_gives_the_default_hooks(tmp_path) -> None:
    for text, why in (("benchmark:\n  name: no-such-benchmark\n", "'no-such-benchmark' cannot be resolved"),
                      ("benchmark: {}\n", "has no benchmark.name"),
                      ("- not a mapping\n", "has no benchmark.name")):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(text)
        hooks, reason = pipeline._resolve_evolve_hooks(cfg)
        assert type(hooks) is EvolveHooks and why in reason
    hooks, reason = pipeline._resolve_evolve_hooks(tmp_path / "missing.yaml")
    assert type(hooks) is EvolveHooks and "cannot read campaign config" in reason


def test_a_raising_plugin_is_unresolved(tmp_path, monkeypatch) -> None:
    name = registry.available()[0]
    cls = registry.BENCHMARKS.get(name)

    def boom(self):
        raise RuntimeError("plugin broke")
    monkeypatch.setattr(cls, "evolve_hooks", boom)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"benchmark:\n  name: {name}\n")
    hooks, reason = pipeline._resolve_evolve_hooks(cfg)
    assert type(hooks) is EvolveHooks and "evolve_hooks() raised" in reason and "plugin broke" in reason


def test_a_benchmark_with_default_hooks_is_resolved(tmp_path, monkeypatch) -> None:
    name = registry.available()[0]
    monkeypatch.setattr(registry.BENCHMARKS.get(name), "evolve_hooks", lambda self: EvolveHooks())
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"benchmark:\n  name: {name}\n")
    hooks, reason = pipeline._resolve_evolve_hooks(cfg)
    assert type(hooks) is EvolveHooks and reason is None


def _build(tmp_path, monkeypatch, yaml_text: str, **fields):
    monkeypatch.setattr(pipeline.run_config, "apply_driver_knobs", lambda path: None)
    monkeypatch.setattr(pipeline.run_config, "activate_evolver_from_config", lambda path: None)
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml_text)
    # PipelineConfig's declared defaults (its factories read run config, so it is not built).
    cfg = s.cfg(**{"gate_basis": "legacy", "campaign": "hooks-test",
                   "reports_root": tmp_path / "reports", "repo_root": tmp_path,
                   "config_path": cfg_path, "pipeline_id_override": None, **fields})
    return pipeline.SelfEvolvePipeline(cfg)


def test_init_warns_with_the_reason_when_unresolved(tmp_path, monkeypatch) -> None:
    p = _build(tmp_path, monkeypatch, "benchmark:\n  name: no-such-benchmark\n")
    assert type(p.hooks) is EvolveHooks
    log = p.run_log_path.read_text()
    assert "EvolveHooks unresolved" in log and "'no-such-benchmark' cannot be resolved" in log
    p.conn.close()


def test_init_raises_under_task_mean_when_unresolved(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="task_mean needs .*has no benchmark.name"):
        _build(tmp_path, monkeypatch, "benchmark: {}\n", gate_basis="task_mean")


def test_init_resolved_benchmark_neither_warns_nor_raises(tmp_path, monkeypatch) -> None:
    name = registry.available()[0]
    monkeypatch.setattr(registry.BENCHMARKS.get(name), "evolve_hooks", lambda self: EvolveHooks())
    p = _build(tmp_path, monkeypatch, f"benchmark:\n  name: {name}\n", gate_basis="task_mean")
    assert type(p.hooks) is EvolveHooks
    assert "unresolved" not in (p.run_log_path.read_text() if p.run_log_path.exists() else "")
    p.conn.close()


def test_hooks_property_defaults_without_init() -> None:
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    assert type(p.hooks) is EvolveHooks
    p._hooks = s.FakeHooks()
    assert isinstance(p.hooks, s.FakeHooks)


def test_the_benchmark_block_reaches_an_evolve_hooks_that_takes_it(tmp_path, monkeypatch) -> None:
    seen = []

    class Marked(EvolveHooks):
        pass

    name = registry.available()[0]
    cls = registry.BENCHMARKS.get(name)
    monkeypatch.setattr(cls, "evolve_hooks", lambda self, block=None: seen.append(block) or Marked())
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"benchmark:\n  name: {name}\n  options:\n    tree: /fx/tree\n  agent_ref: abc\n")
    hooks, reason = pipeline._resolve_evolve_hooks(cfg)
    assert isinstance(hooks, Marked) and reason is None
    assert seen == [{"name": name, "options": {"tree": "/fx/tree"}, "agent_ref": "abc"}]


def test_the_default_evolve_hooks_accepts_a_block() -> None:
    from beagle.benchmarks.base import Benchmark
    assert type(Benchmark.evolve_hooks(object(), {"name": "x"})) is EvolveHooks
