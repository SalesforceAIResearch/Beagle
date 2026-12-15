"""Pinned trees under a hidden directory are denied and covered like the live tree.

Ported from osworld-v2's test_sandbox_beagle_runs_1122, adapted: the hidden trees come from
``sandbox_hide_paths`` (osworld-v2 hard-coded the host's checkout names under its home), and
the deny reason names the configured directory (``hidden:<name>``).
"""
from __future__ import annotations

from pathlib import Path

from beagle.algorithms.darwinx.vendor.evolve.sandbox import (
    Policy,
    covered_trees,
    deny_reason,
    hide_paths,
)
from tests.unit.sandbox_support import HOST, policy

PIN = f"{HOST}/beagle-runs/0123456789ab"


def test_reads_under_beagle_runs_are_denied() -> None:
    pol = policy()
    for path in (
        f"{PIN}/README.md",
        f"{PIN}/scripts/launch_evolve.sh",
        f"{PIN}.path/beagle",
        f"{HOST}/beagle-runs",
        f"{HOST}/beagle-runs/",
    ):
        assert deny_reason(path, pol) == "hidden:beagle-runs", path
    # The live tree keeps its own class; neighbours are not swept in.
    assert deny_reason(f"{HOST}/beagle/README.md", pol) == "hidden:beagle"
    assert deny_reason(f"{HOST}/beagle-runsx/a.txt", pol) is None
    # Nothing configured: nothing host-specific is denied.
    assert deny_reason(f"{PIN}/README.md") is None


def test_beagle_runs_is_in_the_hide_list(tmp_path: Path) -> None:
    (tmp_path / "beagle").mkdir()
    (tmp_path / "beagle-runs").mkdir()
    pol = Policy.from_config([tmp_path / "beagle", tmp_path / "beagle-runs", tmp_path / "absent"], [],
                             home=tmp_path)
    found = covered_trees(pol)
    assert str(tmp_path / "beagle-runs") in found
    assert str(tmp_path / "beagle") in found
    # Only existing directories are covered, as before.
    assert str(tmp_path / "absent") not in found
    assert hide_paths(pol) == found
