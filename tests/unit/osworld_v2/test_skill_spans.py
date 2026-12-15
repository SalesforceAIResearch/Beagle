"""SKILL.md is checked against the claimed tasks' instruction text."""
from __future__ import annotations

from beagle.benchmarks.osworld_v2 import edit_lint


_SENTENCE = (
    "Open the quarterly report for Alice Chen and copy the total 1234.50 into the sheet."
)


def _task(tmp_path):
    (tmp_path / "task_018.py").write_text(
        f'instruction = "{_SENTENCE}"\nrelated_apps = ["chrome"]\n',
        encoding="utf-8",
    )


def _diff(line: str) -> str:
    return (
        "diff --git a/memory/chrome/SKILL.md b/memory/chrome/SKILL.md\n"
        "+++ b/memory/chrome/SKILL.md\n"
        f"+{line}\n"
    )


def test_skill_line_copies_an_instruction_sentence(tmp_path, monkeypatch):
    monkeypatch.setattr(edit_lint, "_TREE", tmp_path)
    _task(tmp_path)
    reasons = edit_lint.lint_diff(_diff(_SENTENCE))
    assert any("instruction text" in reason for reason in reasons)


def test_anchor_warns_when_the_name_is_in_the_claimed_instruction(tmp_path, monkeypatch):
    monkeypatch.setattr(edit_lint, "_TREE", tmp_path)
    _task(tmp_path)
    warnings = edit_lint.warn_skill_anchors(_diff("Then Alice Chen reviews the file."), ["018"])
    assert any("Alice Chen" in item for item in warnings)
    outside = edit_lint.warn_skill_anchors(_diff("Then Bob Smith reviews the file."), ["018"])
    assert outside == []
