"""R17 (+ R27: n=4): edit_lint rejects SKILL.md text copied from a claimed instruction, and host paths.

The R27 decision: a copy is a shared word 4-gram (stop and number words dropped); 2- and
3-word phrases such as "choose the lowest loss" or "one dated reminder" pass. The path rule
is unchanged. The fixtures below are written here, not read from the tree.
"""
from __future__ import annotations

import logging

import pytest

from beagle.algorithms.darwinx._launch import prepare_import_path
from beagle.benchmarks.osworld_v2.edit_lint import lint_diff, lint_skill_copy

prepare_import_path()
from evolve import pipeline  # noqa: E402

INSTRUCTIONS = {
    "T1": "Compare the training runs in the dashboard and report the lowest loss baseline run.",
    "T2": "Open the article and print a two-column copy of it to the desktop.",
    "T3": "Add one dated reminder per listed deadline, with repeat set to never.",
}


def _diff(path: str, lines: list[str]) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n" + \
        "".join(f"+{line}\n" for line in lines)


COPIED = _diff("memory/chrome/SKILL.md", [
    "## Comparing results",
    "- Read every candidate, then report the lowest loss baseline run.",
    "- For a long page, print a two-column copy to the desktop.",
])
SHORT = _diff("memory/chrome/SKILL.md", [
    "- Read every candidate, then choose the lowest loss.",
    "- For a long page, print a two-column copy.",
    "- Leave one dated reminder.",
])
PATHS = _diff("memory/calendar/SKILL.md", [
    "- Import the file from /home/user/Downloads/invite.ics.",
    "- The profile lives in ~/.config/app.",
])
GENERIC = _diff("memory/chrome/SKILL.md", [
    "## Saving a page",
    "- Open the menu, choose Save page as, and pick the folder in the dialog.",
    "- Confirm the file name, press Enter, then check the downloads list.",
    "- Type <file name> into the name field. Visit chrome://downloads or https://example.org/help.",
    "- Use File > Save As; and/or press Ctrl+S.",
])


def test_the_ngram_length_is_four() -> None:
    from beagle.benchmarks.osworld_v2 import edit_lint
    assert edit_lint.COPY_NGRAM_N == 4


def test_four_grams_copied_from_claimed_instructions_are_rejected() -> None:
    reasons, details = lint_skill_copy(COPIED, INSTRUCTIONS)
    assert reasons == ["memory/chrome/SKILL.md: copies claimed instruction text (3 n-gram(s))"]
    assert "memory/chrome/SKILL.md: n-gram 'print two-column copy desktop' from claimed task T2" in details
    assert "memory/chrome/SKILL.md: n-gram 'report lowest loss baseline' from claimed task T1" in details
    assert "memory/chrome/SKILL.md: n-gram 'lowest loss baseline run' from claimed task T1" in details
    # The reason itself carries neither the n-gram nor the task id.
    assert not any("lowest loss" in r or "T1" in r or "T2" in r for r in reasons)


def test_two_and_three_word_phrases_pass() -> None:
    # "choose the lowest loss", "two-column copy", "one dated reminder" (number words
    # and "per" are function words) share at most 3 content words with an instruction.
    assert lint_skill_copy(SHORT, INSTRUCTIONS) == ([], [])


def test_each_four_gram_alone_is_rejected() -> None:
    for line, task in (("- Report the Lowest Loss Baseline run.", "T1"),
                       ("- Print a two-column copy to the desktop.", "T2"),
                       ("- Use one dated reminder per listed deadline.", "T3")):
        reasons, details = lint_skill_copy(_diff("memory/chrome/SKILL.md", [line]), INSTRUCTIONS)
        assert reasons and any(f"claimed task {task}" in d for d in details), line


def test_absolute_and_home_paths_are_rejected() -> None:
    reasons, details = lint_skill_copy(PATHS, INSTRUCTIONS)
    assert reasons == ["memory/calendar/SKILL.md: absolute or home path (2)"]
    assert details == [
        "memory/calendar/SKILL.md: path '/home/user/Downloads/invite.ics'",
        "memory/calendar/SKILL.md: path '~/.config/app'",
    ]


def test_a_generic_procedure_passes() -> None:
    assert lint_skill_copy(GENERIC, INSTRUCTIONS) == ([], [])
    assert lint_diff(GENERIC) == []


def test_placeholders_and_removed_lines_do_not_count() -> None:
    text = _diff("memory/chrome/SKILL.md", ["- Pick <the lowest> loss later."]).replace(
        "+- Pick", "-- choose the lowest loss\n+- Pick")
    assert lint_skill_copy(text, INSTRUCTIONS) == ([], [])


def test_only_skill_files_are_checked() -> None:
    text = _diff("memory/chrome/notes.md", ["choose the lowest loss"]) + \
        _diff("harness/agent.py", ["# /home/user/x/y and the lowest loss"])
    assert lint_skill_copy(text, INSTRUCTIONS) == ([], [])


def _pipe(tmp_path):
    """Merged code: the lint runs through the benchmark hook (OSWorldEvolveHooks.edit_lint) via
    the pipeline's _hook_edit_lint / _record_edit_lint (osworld-v2: _skill_copy_lint)."""
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.log = logging.getLogger("r17")
    pipe._hooks = OSWorldEvolveHooks()
    pipe.claimed_tasks = ["T1", "T2"]
    pipe._instructions = dict(INSTRUCTIONS)
    written: dict[str, str] = {}
    pipe._write_stage = lambda name, body: written.__setitem__(name, body)
    return pipe, written


def _copy_reasons(violations) -> list[str]:
    return list(dict.fromkeys(f"{v.file}: {v.pattern}" for v in violations if v.kind == "skill_copy"))


def test_pipeline_lint_report_holds_the_details_and_reasons_do_not(tmp_path) -> None:
    pipe, written = _pipe(tmp_path)
    lint = pipe._hook_edit_lint(COPIED + PATHS)
    reasons = _copy_reasons(lint)
    assert len(reasons) == 2 and sum(1 for v in lint if v.kind == "skill_copy" and v.line) == 5
    layer2 = pipe._record_edit_lint(1, COPIED + PATHS, lint)
    body = written["iter_1_lint.txt"]
    assert body.startswith("reject\n")
    assert "n-gram 'report lowest loss baseline' from claimed task T1" in body
    assert "path '~/.config/app'" in body
    for reason in layer2:
        assert "T1" not in reason and "T2" not in reason and "lowest loss" not in reason


def test_pipeline_lint_uses_the_claimed_instructions_only(tmp_path) -> None:
    pipe, _ = _pipe(tmp_path)
    pipe.claimed_tasks = ["T2"]
    details = [v.line for v in pipe._hook_edit_lint(COPIED) if v.kind == "skill_copy" and v.line]
    assert all("T1" not in d for d in details)
    assert any("two-column copy" in d for d in details)


@pytest.mark.parametrize("instructions", [{}, {"T1": ""}])
def test_no_instruction_text_still_checks_paths(instructions) -> None:
    assert lint_skill_copy(COPIED, instructions) == ([], [])
    assert lint_skill_copy(PATHS, instructions)[0]
