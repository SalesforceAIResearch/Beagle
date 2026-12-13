"""R41: the osworld-v2 runner gets the configured num_envs up to the launcher's VM cap; above it
the eval is refused (it used to be clamped to 8 in silence)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import beagle.benchmarks.osworld_v2 as osw
from beagle.benchmarks.osworld_v2 import eval_lock

OPTIONS = {
    "tree": "/nonexistent/tree", "python": "python3", "memory_enabled": "on", "thinking": "off",
    "model": "m", "effort": "max", "max_tokens": "1", "max_steps": "1", "agentic_max_turns": "1",
    "agentic_wallclock_budget_s": "1", "provider_name": "aws", "region": "r", "snapshot_name": "s",
    "volume_size": "1", "observation_type": "screenshot", "action_space": "a", "eval_version": "v2",
    "client_password": "x", "cache_dir": "/nonexistent/cache",
}


def _rollout(tmp_path, monkeypatch, num_envs) -> tuple[list[str], str]:
    monkeypatch.setattr(osw, "_OPTIONS", dict(OPTIONS, num_envs=str(num_envs)))
    checkout = tmp_path / "checkout"
    checkout.mkdir(exist_ok=True)
    seen: dict = {}
    monkeypatch.setattr(osw, "write_watcher_stamp", lambda native: "stamp")
    monkeypatch.setattr(osw, "_materialize_evolvee", lambda agent, run_dir: (checkout, "repo@x HEAD=" + "a" * 40))
    monkeypatch.setattr(osw, "_preflight_evolvee_import", lambda c, p: None)
    monkeypatch.setattr(osw, "_preflight_model_slots", lambda c: None)
    monkeypatch.setattr(osw, "write_stall_counts", lambda native: {})
    monkeypatch.setattr(osw, "harvest_teachers", lambda native, run_dir: 0)
    monkeypatch.setattr(osw, "write_seen_column", lambda native, checkout, ids: {})
    monkeypatch.setattr(osw, "_outcome", lambda task, native: SimpleNamespace(error=None, reward=1.0))
    monkeypatch.setattr(osw, "_write_task_record", lambda result, run_dir, seen=None: None)

    def run(cmd, **kw):
        seen["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(osw.subprocess, "run", run)
    items = [(SimpleNamespace(task_id="043__s0"), None)]
    list(osw.OSWorldV2Harness().rollout(None, items, runtime=None, run_dir=tmp_path / "run"))
    return seen["cmd"], ""


def _num_envs(cmd: list[str]) -> int:
    return int(cmd[cmd.index("--num_envs") + 1])


@pytest.mark.parametrize("configured", [15, 3])
def test_runner_gets_the_configured_num_envs(tmp_path, monkeypatch, capsys, configured) -> None:
    cmd, _ = _rollout(tmp_path, monkeypatch, configured)
    assert _num_envs(cmd) == configured
    assert f"[osworld-v2] runner num_envs {configured} (configured {configured})" in capsys.readouterr().err


def test_above_the_cap_is_refused_not_clamped(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match=r"num_envs 20 exceeds the VM cap 15"):
        _rollout(tmp_path, monkeypatch, 20)
    with pytest.raises(ValueError, match=r"num_envs 16 exceeds the VM cap 15"):
        _rollout(tmp_path, monkeypatch, 16)


def test_one_cap_shared_with_the_launcher(monkeypatch) -> None:
    """Merged code: options.vm_cap (osworld-v2: RELAY_VM_CAP), read by the harness and the
    launcher preflight through the same eval_lock.config_env_cap."""
    monkeypatch.setattr(osw, "_OPTIONS", {})
    assert eval_lock.config_env_cap() == eval_lock.vm_cap() - eval_lock.KEPT_INSTANCES == 15
    monkeypatch.setattr(osw, "_OPTIONS", {"vm_cap": "10"})
    assert eval_lock.config_env_cap("10") == 9 and osw.runner_num_envs(9) == 9
    with pytest.raises(ValueError, match="options.vm_cap"):
        osw.runner_num_envs(10)
    preflight = (Path(osw.__file__).resolve().parent / "preflight.py").read_text()
    assert 'el.config_env_cap(options.get("vm_cap"))' in preflight
    assert "_MAX_ENVS" not in Path(osw.__file__).read_text()
