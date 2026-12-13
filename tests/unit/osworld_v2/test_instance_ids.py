"""R64: every episode dir carries the VM instance id it ran on (instance.txt)."""
from __future__ import annotations

from beagle.benchmarks import osworld_v2 as ow
from tests.unit.osworld_v2.test_zero_table import _line


def test_every_episode_of_a_synthetic_run_has_its_instance_id(tmp_path) -> None:
    native = tmp_path / "native"
    tasks = native / "agent" / "screenshot" / "m" / "tasks"
    for sample in ("043__s0", "028__s0", "030__s1", "030__s2"):
        (tasks / sample).mkdir(parents=True)
        (tasks / sample / "result.txt").write_text("1.0\n")
    (native / "runner.log").write_text("".join([
        _line("01:00:00", "INFO", "manager", 1, "Waiting for instance i-a1 to be running..."),
        _line("01:00:10", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 043__s0"),
        _line("01:10:00", "INFO", "lib_run_single", 1, "Result: 1.00"),
        _line("01:10:02", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 028__s0"),
        _line("01:10:04", "INFO", "provider", 1, "Waiting for instance i-a2 to be running..."),
        _line("01:20:00", "INFO", "lib_run_single", 1, "Result: 1.00"),
        _line("01:20:01", "INFO", "manager", 1, "Waiting for instance i-a3 to be running..."),
        _line("01:21:00", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 030__s2"),
        _line("01:00:00", "INFO", "manager", 2, "Waiting for instance i-b1 to be running..."),
        _line("01:25:00", "INFO", "runner", 2, "[EnvProcess-2][Example ID]: 030__s1"),
    ]))
    written = ow.write_instance_ids(native)
    assert written == {"043__s0": "i-a1", "028__s0": "i-a2", "030__s1": "i-b1", "030__s2": "i-a3"}
    for sample, instance in written.items():
        assert (tasks / sample / "instance.txt").read_text() == instance + "\n"


def test_an_episode_without_its_own_vm_gets_no_stale_id(tmp_path) -> None:
    native = tmp_path / "native"
    tasks = native / "a" / "tasks"
    for sample in ("043__s0", "028__s0"):
        (tasks / sample).mkdir(parents=True)
    (native / "runner.log").write_text("".join([
        _line("01:00:00", "INFO", "manager", 1, "Waiting for instance i-a1 to be running..."),
        _line("01:00:10", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 043__s0"),
        _line("01:10:00", "INFO", "lib_run_single", 1, "Result: 1.00"),
        _line("01:10:02", "INFO", "runner", 1, "[EnvProcess-1][Example ID]: 028__s0"),
    ]))
    assert ow.write_instance_ids(native) == {"043__s0": "i-a1"}
    assert not (tasks / "028__s0" / "instance.txt").exists()


def test_the_rollout_writes_them_after_the_run() -> None:
    from pathlib import Path
    src = Path(ow.__file__).read_text()
    assert "write_instance_ids(native)                       # R64" in src
