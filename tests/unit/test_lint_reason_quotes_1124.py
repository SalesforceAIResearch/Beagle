"""R59 (ported): a lint-rejected iteration's ``iter_<i>_lint.txt``, as the pipeline writes it from
``hooks.edit_lint``, reads back in the lineage history as the rule plus the offending span, with
the task id masked. Rewritten against fake hooks (osworld-v2 wrote the file by hand)."""
from __future__ import annotations

from beagle.algorithms.darwinx.vendor.evolve import lineage_history as lh
from tests.unit import task_mean_support as tm

INSTRUCTION = "Fill in the order form from the spreadsheet already open in the editor."


def _diff(line: str, path: str = "memory/vs_code/SKILL.md") -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+{line}\n"


def _items(tmp_path, diff: str) -> list[str]:
    p = tm.lineage_pipe(tmp_path, claimed=("075",))
    p._hooks = tm.LintHooks()
    p._instructions = {"075": INSTRUCTION}
    p.pipeline_log_dir = tmp_path / "pipelines" / "p1"
    p.pipeline_log_dir.mkdir(parents=True)
    p._record_edit_lint(1, diff, p._hook_edit_lint(diff))
    return lh.lint_items(tmp_path, "p1", 1, mask=lambda text: lh.mask_task_ids(text, {"075"}))


def test_a_copy_reject_is_rule_1_with_the_ngram_and_no_task_id(tmp_path) -> None:
    items = _items(tmp_path, _diff("Fill from the spreadsheet already open in the editor."))
    assert items == [("rule 1 (copied instruction words) in memory/vs_code/SKILL.md: "
                      "'spreadsheet already open editor' (words shared with a claimed task)")]
    assert "075" not in items[0]
    assert lh._reason("reverted_layer2", "", [], [], items).startswith("lint reject: rule 1 (copied")


def test_a_path_reject_is_rule_2_with_the_path(tmp_path) -> None:
    items = _items(tmp_path, _diff("Save the page to ~/Desktop/page.html.", "memory/calc/SKILL.md"))
    assert items == ["rule 2 (absolute or home path) in memory/calc/SKILL.md: '~/Desktop/page.html'"]


def test_a_clean_diff_gives_no_item(tmp_path) -> None:
    assert _items(tmp_path, _diff("Open the menu and pick Save page as.")) == []
