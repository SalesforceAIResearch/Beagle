"""R36a (2026-11-23): a rule that constrains proposer output must also be in the proposer
prompt. The analyze/implement templates state the SKILL.md copy and path rules that
edit_lint enforces, with the lint's own n, and their examples behave as labelled."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from beagle.benchmarks.osworld_v2 import edit_lint

PROMPTS = Path(edit_lint.__file__).parent / "prompts"
INSTRUCTION = "Export the quarterly sales chart as a PNG into the reports folder"


def _diff(line: str) -> str:
    return ("diff --git a/memory/x/SKILL.md b/memory/x/SKILL.md\n"
            "--- a/memory/x/SKILL.md\n+++ b/memory/x/SKILL.md\n@@ -0,0 +1 @@\n+" + line + "\n")


def _examples(text: str) -> list[tuple[str, str]]:
    return re.findall(r"^- (Violates rule \d|Complies): `([^`]+)`", text, flags=re.M)


@pytest.mark.parametrize("name", ["analyze.md", "implement.md"])
def test_template_states_lint_rules_with_lint_n(name):
    # R39: the rules are rendered from the lint constants ({{ lint_rules_block }}).
    assert "{{ lint_rules_block }}" in (PROMPTS / name).read_text()
    text = edit_lint.lint_rules_block()
    assert "## SKILL.md text rules" in text
    assert f"No {edit_lint.COPY_NGRAM_N} consecutive content words from any task instruction" in text
    assert "or from a trace's restatement of a task" in text
    assert "No absolute or home paths" in text
    assert "`<placeholder>`" in text


@pytest.mark.parametrize("name", ["analyze.md", "implement.md"])
def test_template_examples_match_the_lint(name):
    examples = _examples((PROMPTS / name).read_text())
    assert len(examples) == 4
    for label, line in examples:
        reasons, _ = edit_lint.lint_skill_copy(_diff(line), {"999": INSTRUCTION})
        if label == "Complies":
            assert reasons == [], (label, line, reasons)
        else:
            assert reasons, (label, line)
            kind = "copies claimed instruction text" if label.endswith("1") else "absolute or home path"
            assert any(kind in r for r in reasons), (label, line, reasons)
