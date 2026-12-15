"""R59: a lint-rejected lineage entry names the lint rule and quotes the offending span."""
from __future__ import annotations

from tests.unit.test_lineage_history_1124 import lh


def _items(tmp_path, body: str, tasks=()) -> list[str]:
    d = tmp_path / "pipelines" / "p1"
    d.mkdir(parents=True)
    (d / "iter_1_lint.txt").write_text(body)
    # Merged code: the caller masks the known task ids (lh.mask_task_ids); osworld-v2 masked
    # every 3-digit number.
    return lh.lint_items(tmp_path, "p1", 1, (lambda t: lh.mask_task_ids(t, tasks)) if tasks else None)


def test_a_4gram_reject_is_rule_1_with_the_ngram_and_no_task_id(tmp_path) -> None:
    items = _items(tmp_path, "reject\nmemory/vs_code/SKILL.md: copies claimed instruction text (1 n-gram(s))\n"
                             "memory/vs_code/SKILL.md: n-gram 'spreadsheet already open editor' from claimed task 075\n")
    assert items == ["rule 1 (copied instruction words) in memory/vs_code/SKILL.md: "
                     "'spreadsheet already open editor' (words shared with a claimed task)"]
    assert "075" not in items[0]
    assert lh._reason("reverted_layer2", "", [], [], items).startswith("lint reject: rule 1 (copied")


def test_a_grader_word_reject_is_rule_4_with_the_sentence(tmp_path) -> None:
    sentence = "Collect the open dates in a short list and run a format checker over all rows"
    items = _items(tmp_path, f"reject\nmemory/calendar/SKILL.md: matched 'checker' in '{sentence}'\n")
    assert items == [f"rule 4 (grading word) in memory/calendar/SKILL.md: 'checker' in '{sentence}'"]




def test_a_task_id_in_any_quote_is_masked(tmp_path) -> None:
    items = _items(tmp_path, "reject\nmemory/calc/SKILL.md: names a task id in 'Unlike task 043, keep 0.075 and 1,000'\n"
                             "memory/calc/SKILL.md: run path in 'see results/043/run.log'\n", tasks=["043"])
    assert items == ["rule 5 (task id) in memory/calc/SKILL.md: 'Unlike task <task id>, keep 0.075 and 1,000'",
                     "rule 6 (run path or artifact) in memory/calc/SKILL.md: 'see results/<task id>/run.log'"]


def test_inherited_and_clean_lines_give_no_item(tmp_path) -> None:
    assert _items(tmp_path, "clean\ninherited lint hits: 1\ninherited memory/calendar/SKILL.md:19 rule 2\n") == []


def test_a_task_id_right_after_the_quote_mark_is_masked_too(tmp_path) -> None:
    items = _items(tmp_path, "reject\nmemory/calc/SKILL.md: names a task id in '043 is the one'\n", tasks=["043"])
    assert items == ["rule 5 (task id) in memory/calc/SKILL.md: '<task id> is the one'"]
