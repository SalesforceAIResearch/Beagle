"""Provenance sidecars and the skill-coverage check."""

from __future__ import annotations

from beagle.algorithms.darwinx._launch import prepare_import_path
from beagle.benchmarks.osworld_v2.edit_lint import (
    format_failing_traces,
    format_missing_skills,
    lint_diff,
    missing_skill_coverage,
)

prepare_import_path()


def _diff(path: str, line: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@\n"
        f"+{line}\n"
    )




def test_skill_md_run_path_is_a_reject() -> None:
    reasons = lint_diff(_diff("memory/chrome/SKILL.md", "see results/run/traj.jsonl"))
    assert reasons
    assert any("run path" in reason for reason in reasons)


def test_missing_skill_directory_lists_the_apps() -> None:
    missing = missing_skill_coverage(
        {"072": ["chrome"], "084": ["vscode", "reaper"], "043": ["chrome", "calendar"]},
        {"reaper", "calendar"},
    )
    assert missing == [("072", ["chrome", "multi_apps"])]
    text = format_missing_skills(missing)
    assert "072: chrome" in text
    assert "SKILL.md" in text


def test_failing_traces_omit_passes() -> None:
    text = format_failing_traces([
        ("084", "084__s0", 1.0, "/tmp/084__s0/traj.jsonl"),
        ("084", "084__s1", 0.92, "/tmp/084__s1/traj.jsonl"),
    ])
    assert "084__s1" in text
    assert "084__s0" not in text
    assert format_failing_traces([("084", "084__s0", 1.0, "/tmp/t")]) == ""
