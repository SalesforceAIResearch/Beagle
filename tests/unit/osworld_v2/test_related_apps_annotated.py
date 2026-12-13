"""related_apps() and the instruction blob accept the annotated assignment."""
from __future__ import annotations

from pathlib import Path

import pytest

import beagle.benchmarks.osworld_v2.edit_lint as edit_lint



def _task(root: Path, task: str, apps_line: str) -> None:
    root.joinpath(f"task_{task}.py").write_text(
        "class Task:\n"
        f"    instruction = 'Fix the thing in task {task}.'\n"
        f"    {apps_line}\n",
        encoding="utf-8",
    )


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    _task(tmp_path, "901", "related_apps = ['chrome', 'vscode']")
    _task(tmp_path, "902", "related_apps: list[str] = ['chrome', 'reaper']")
    _task(tmp_path, "903", "related_apps: list[str] = []")
    _task(tmp_path, "904", "related_apps = []")
    return tmp_path


def test_both_forms_resolve(tree: Path) -> None:
    assert edit_lint.related_apps("901", tree) == ["chrome", "vscode"]
    assert edit_lint.related_apps("902", tree) == ["chrome", "reaper"]
    assert edit_lint.related_apps("903", tree) == []
    assert edit_lint.related_apps("904", tree) == []
    assert edit_lint.related_apps("999", tree) == []


def test_instruction_blob_uses_the_same_parse(tree: Path, monkeypatch) -> None:
    monkeypatch.setattr(edit_lint, "_TREE", tree)
    blob = edit_lint._instruction_blob("chrome")
    assert "task 901" in blob and "task 902" in blob
    assert "task 903" not in blob and "task 904" not in blob
    assert "task 902" in edit_lint._instruction_blob("reaper")


