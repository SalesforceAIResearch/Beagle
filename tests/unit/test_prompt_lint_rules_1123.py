"""R36a (ported; CLAUDE.md "proposer rules live in the prompt too"): a rule that rejects proposer
output is shown in the proposer prompt, and the two agree.

The analyze and implement prompts carry ``hooks.lint_rules_text`` (appended when the template has
no ``{{ lint_rules_block }}`` slot), and each labelled example in that text is judged by
``hooks.edit_lint`` as labelled. Rewritten against :class:`task_mean_support.LintHooks`.
"""
from __future__ import annotations

import re

import pytest

from tests.unit import task_mean_support as tm


def _examples(text: str) -> list[tuple[str, str]]:
    return re.findall(r"^- (Violates rule \d|Complies): `([^`]+)`", text, flags=re.MULTILINE)


def _diff(line: str) -> str:
    return ("diff --git a/memory/x/SKILL.md b/memory/x/SKILL.md\n--- a/memory/x/SKILL.md\n"
            "+++ b/memory/x/SKILL.md\n@@ -0,0 +1 @@\n+" + line + "\n")


@pytest.mark.parametrize("builder", ["analyze", "implement"])
def test_the_prompt_states_the_rules_the_lint_enforces(tmp_path, builder) -> None:
    hooks = tm.LintHooks()
    text = tm.render(builder, tmp_path, hooks=hooks)
    rules = hooks.lint_rules_text(tmp_path)
    assert text.count(rules) == 1
    assert f"No {hooks.NGRAM} consecutive content words from a claimed task instruction" in text
    assert "No absolute or home paths" in text


@pytest.mark.parametrize("builder", ["analyze", "implement"])
def test_the_prompt_examples_match_the_lint(tmp_path, builder) -> None:
    hooks = tm.LintHooks()
    examples = _examples(tm.render(builder, tmp_path, hooks=hooks))
    assert len(examples) == 4
    for label, line in examples:
        found = hooks.edit_lint(_diff(line), {"999": hooks.EXAMPLE_INSTRUCTION})
        if label == "Complies":
            assert found == [], (label, line, found)
        else:
            kind = "copy" if label.endswith("1") else "path"
            assert [v.kind for v in found] and {v.kind for v in found} == {kind}, (label, line, found)


@pytest.mark.parametrize("builder", ["analyze", "implement"])
def test_default_hooks_show_no_rules(tmp_path, builder) -> None:
    golden = (tm.harness.GOLDEN_DIR / "prompts" / f"prompt_{builder}_evolve.txt").read_text()
    assert tm.render(builder, tmp_path) == golden
