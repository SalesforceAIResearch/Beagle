"""R40 (ported): parent skill lines the benchmark's edit lint would reject are shown to the proposer.

The scan runs the same ``hooks.edit_lint`` on each parent ``<skill root>/*/SKILL.md`` line as a
one-line diff, before analyze. Hits are logged, listed in the prompt after the lint rules and in
``iter_<i>_lint.txt``; they never reject. Default hooks: no scan. Rewritten against fake hooks.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

from tests.unit import task_mean_support as tm

INSTRUCTION = "Fill in the order form from the spreadsheet already open in the editor, using the receipts folder."
BAD = "Fill from the spreadsheet already open in the editor and from `<the receipts folder>`."
CLEAN = "Fill from `<the sheet the user opened>` and `<the receipts folder>`."


class Hooks(tm.LintHooks):
    def edit_lint(self, diff_text, claimed_instructions, *, warn_only=False):
        filled = {t: (text or INSTRUCTION) for t, text in claimed_instructions.items()}
        return super().edit_lint(diff_text, filled, warn_only=warn_only)


def _pipe(tmp_path, lines: list[str], hooks=None):
    repo, _sha = tm.skill_repo(tmp_path, {"memory/vs_code/SKILL.md": "# VS Code\n\n" + "\n".join(lines) + "\n"})
    p = tm.lineage_pipe(repo, claimed=("075",))
    p._hooks = hooks if hooks is not None else Hooks()
    return p


def test_an_offending_parent_line_is_listed_after_the_rules(tmp_path, caplog) -> None:
    p = _pipe(tmp_path, ["Intro line.", "", BAD])
    with caplog.at_level(logging.INFO):
        p._inherited_lint = p._inherited_lint_hits()
    assert p._inherited_lint == [("memory/vs_code/SKILL.md", 5, "copy", BAD)]
    text = p._lint_rules_text()
    assert text.startswith(p.hooks.lint_rules_text(p.worktree.monet_dir))
    assert "The current skill files already break the lint (copy) in these lines:" in text
    assert f"- memory/vs_code/SKILL.md:5 (copy): {BAD}" in text
    assert "leaving them unchanged is fine only if you do not edit them" in text
    assert INSTRUCTION not in text                                   # the line, not the instruction
    assert "inherited lint hits: 1" in caplog.text
    assert "inherited lint hit memory/vs_code/SKILL.md:5 copy" in caplog.text
    out: dict[str, str] = {}
    p._write_stage = lambda name, body: out.__setitem__(name, body)
    p._edit_lint = {"result": "clean", "reasons": [], "details": []}
    p._write_lint_report(1)
    assert out["iter_1_lint.txt"].endswith("inherited lint hits: 1\ninherited memory/vs_code/SKILL.md:5 copy")


def test_a_clean_parent_adds_nothing(tmp_path) -> None:
    p = _pipe(tmp_path, [CLEAN])
    p._inherited_lint = p._inherited_lint_hits()
    assert p._inherited_lint == []
    assert p._lint_rules_text() == p.hooks.lint_rules_text(p.worktree.monet_dir)


def test_the_hits_follow_the_lint(tmp_path) -> None:
    class Stricter(Hooks):
        def edit_lint(self, diff_text, claimed_instructions, *, warn_only=False):
            from beagle.benchmarks.base import LintViolation
            extra = [LintViolation("word", "matched 'clean'", None, "")] if "clean" in diff_text else []
            return super().edit_lint(diff_text, claimed_instructions, warn_only=warn_only) + extra

    p = _pipe(tmp_path, ["Save to /home/user/out.", "A clean line."], hooks=Stricter())
    assert [(n, k) for _f, n, k, _l in p._inherited_lint_hits()] == [(3, "path"), (4, "word")]


def test_both_prompts_carry_it(tmp_path) -> None:
    p = _pipe(tmp_path, [BAD])
    hits = p._inherited_lint_hits()
    repo = p.worktree.monet_dir

    def setup(q):
        q.worktree = SimpleNamespace(monet_dir=repo, eval_dir=q.worktree.eval_dir, monet_branch="b")
        q._skill_root = lambda: "memory"
        q._inherited_lint = hits
        q.claimed_tasks = ["075"]

    for builder in ("analyze", "implement"):
        text = tm.render(builder, tmp_path / builder, hooks=Hooks(), setup=setup)
        assert text.count("- memory/vs_code/SKILL.md:3 (copy): ") == 1, builder


def test_code_nodes_and_default_hooks_do_not_scan(tmp_path) -> None:
    p = _pipe(tmp_path, [BAD])
    p._is_code_node = lambda: True
    assert p._inherited_lint_hits() == []
    q = _pipe(tmp_path / "q", [BAD], hooks=tm.FakeHooks())
    assert q._inherited_lint_hits() == [] and q._lint_rules_text() == ""


def test_the_iteration_scans_before_analyze_and_reports_the_hits(tmp_path, monkeypatch) -> None:
    order: list[str] = []
    hit = ("memory/vs_code/SKILL.md", 3, "copy", BAD)

    def hits(self):
        order.append("scan")
        return [hit]

    monkeypatch.setattr(tm.pipeline.SelfEvolvePipeline, "_inherited_lint_hits", hits)
    diff = ("diff --git a/memory/x/SKILL.md b/memory/x/SKILL.md\n--- a/memory/x/SKILL.md\n"
            "+++ b/memory/x/SKILL.md\n@@ -0,0 +1 @@\n+- Open the menu.\n")
    _out, p, rec = tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", hooks=Hooks(), diff=diff,
                                   claimed={"075": [1.0] * 3}, canaries={"C": [1.0] * 3},
                                   parent={"075": [0.0] * 3, "C": [1.0] * 3})
    assert order == ["scan"] and p._inherited_lint == [hit]
    assert rec["written"]["iter_1_lint.txt"].endswith("inherited lint hits: 1\ninherited memory/vs_code/SKILL.md:3 copy")
