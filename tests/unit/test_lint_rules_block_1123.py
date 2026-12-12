"""R39 (ported): the lint rules in the prompt come from the benchmark's lint, not from a copy.

Change what the lint enforces and the prompt text changes with it; a template with a
``{{ lint_rules_block }}`` slot (``prompt_dir``) places the rules there, once. Rewritten against
fake hooks.
"""
from __future__ import annotations

import pytest

from tests.unit import task_mean_support as tm

COPY4 = ("diff --git a/memory/x/SKILL.md b/memory/x/SKILL.md\n--- a/memory/x/SKILL.md\n"
         "+++ b/memory/x/SKILL.md\n@@ -0,0 +1 @@\n+Export the quarterly sales chart first.\n")


class Five(tm.LintHooks):
    NGRAM = 5


def test_changing_the_lint_changes_the_prompt(tmp_path) -> None:
    before = tm.render("analyze", tmp_path / "a", hooks=tm.LintHooks())
    after = tm.render("analyze", tmp_path / "b", hooks=Five())
    assert "No 4 consecutive content words" in before and "No 5 consecutive" not in before
    assert "No 5 consecutive content words" in after and "No 4 consecutive" not in after
    instruction = {"T": tm.LintHooks.EXAMPLE_INSTRUCTION}
    assert tm.LintHooks().edit_lint(COPY4, instruction)                 # 4 words copied: rejected
    assert Five().edit_lint(COPY4, instruction) == []                   # ... not under n=5


@pytest.mark.parametrize("name", ["analyze.md", "implement.md"])
def test_a_template_slot_places_the_block_once(tmp_path, name) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / name).write_text("Head {{ claimed_tasks }}\n\n{{ lint_rules_block }}\n\nTail\n")
    hooks = tm.LintHooks()
    text = tm.render(name.split(".")[0], tmp_path / "run", hooks=hooks, prompt_dir=str(prompts))
    rules = hooks.lint_rules_text(tmp_path)
    assert text.count(rules) == 1
    assert text.index("Head") < text.index(rules) < text.index("Tail")


def test_the_block_is_the_hook_text_plus_inherited_hits(tmp_path) -> None:
    p = tm.lineage_pipe(tmp_path, claimed=("075",))
    p._hooks = tm.LintHooks()
    assert p._lint_rules_text() == tm.LintHooks().lint_rules_text(tmp_path)
    p._inherited_lint = [("memory/a/SKILL.md", 2, "path", "Save to /tmp/x.")]
    assert p._lint_rules_text().endswith(
        "- memory/a/SKILL.md:2 (path): Save to /tmp/x.\nRewrite those lines in task-independent words in this "
        "iteration; leaving them unchanged is fine only if you do not edit them.")
