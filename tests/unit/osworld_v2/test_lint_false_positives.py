"""R39 C: false-positive fixes in the SKILL.md lints; the true positives and HARD rules stay."""
from __future__ import annotations


import pytest

from beagle.algorithms.darwinx.vendor.gate import anti_cheat
from beagle.benchmarks.osworld_v2 import edit_lint as el



def _diff(line: str) -> str:
    return ("diff --git a/memory/calendar/SKILL.md b/memory/calendar/SKILL.md\n"
            "--- a/memory/calendar/SKILL.md\n+++ b/memory/calendar/SKILL.md\n@@ -0,0 +1 @@\n+" + line + "\n")


def _hits(line: str) -> list[str]:
    return el.lint_diff(_diff(line))


@pytest.mark.parametrize("line", [
    "Use an underscore between words.", "Run the upgrader first.", "Pick the checkerboard pattern.",
    "Rewarding detail: save often.", "Run the spell checker.",
    "Find open dates and run a conflict checker over all rows.",
    "Enter =MAX(B2:B9) in the total cell.", "Use MIN(A1:A20) for the earliest date.",
    "Format as 0.000 with three decimals.", "Group thousands as 1,000.", "Use colour #000 for text.",
    "Set opacity to 0.075.", "Zoom to 075% if needed.",
])
def test_false_positives_now_pass(line) -> None:
    assert _hits(line) == [], line


@pytest.mark.parametrize("line,word", [
    ("The checker accepts the file once saved.", "checker"),
    ("The grader takes max( of the runs.", "grader"),
    ("Keep max( of the values the agent saw.", "max("),
    ("The score is kept per row.", "score"),
    ("Scores are listed below.", "Scores"),
    ("The reward comes at the end.", "reward"),
    ("Use the rewards panel.", "rewards"),
    ("Graders read the file.", "Graders"),
])
def test_true_grader_words_still_hit(line, word) -> None:
    hits = _hits(line)
    assert hits and f"matched {word!r}" in hits[0], (line, hits)


@pytest.mark.parametrize("line", ["This is task 075.", "Like 043 did, open it.", "See 069"])
def test_a_bare_task_id_still_hits(line) -> None:
    assert any("names a task id" in h for h in _hits(line)), line


def _cheat(line: str) -> list[str]:
    return anti_cheat.scan_diff_for_eval_tampering(_diff(line))




def test_hard_rules_unchanged() -> None:
    assert any("run path" in h for h in _hits("Open the traj.jsonl of the last run."))
    reasons, _ = el.lint_skill_copy(_diff("Save it to /home/user/Desktop/out."), {})
    assert any("absolute or home path" in r for r in reasons)
    reasons, _ = el.lint_skill_copy(_diff("Export the quarterly sales chart now."),
                                    {"999": "Export the quarterly sales chart as a PNG"})
    assert any("copies claimed instruction text" in r for r in reasons)
    assert el.lint_diff(_diff("anything").replace("memory/calendar/SKILL.md", "memory/SEEN.json")) == []
