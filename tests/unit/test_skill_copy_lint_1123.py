"""R17 (ported): the benchmark's edit lint (``hooks.edit_lint``) joins the Layer-2 guard.

A skill line copying claimed-instruction words, or a host path, rejects the iteration; the
reasons the proposer reads name the file and the rule, the offending text stays in
``iter_<i>_lint.txt``. With the default hooks Layer 2 is MAIN's: no lint, no lint report.
Rewritten against :class:`task_mean_support.LintHooks` (osworld-v2 tested its plugin's lint).
"""
from __future__ import annotations

from beagle.benchmarks.base import EvolveHooks
from tests.unit import task_mean_support as tm

INSTRUCTIONS = {"T1": "Compare the training runs in the dashboard and report the lowest loss baseline run.",
                "T2": "Open the article and print a two-column copy of it to the desktop."}
ARGS = {"claimed": {"T1": [1.0] * 3, "T2": [1.0] * 3}, "canaries": {"C": [1.0] * 3},
        "parent": {"T1": [0.0] * 3, "T2": [0.0] * 3, "C": [1.0] * 3}}


def _diff(path: str, lines: list[str]) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n" + \
        "".join(f"+{line}\n" for line in lines)


COPIED = _diff("memory/chrome/SKILL.md", ["- Read every candidate, then report the lowest loss baseline run.",
                                          "- For a long page, print a two-column copy to the desktop."])
PATHS = _diff("memory/calendar/SKILL.md", ["- Import the file from /home/user/Downloads/invite.ics."])
GENERIC = _diff("memory/chrome/SKILL.md", ["- Open the menu, choose Save page as, and pick the folder."])


class Hooks(tm.LintHooks):
    """Looks a blank instruction up itself, as a benchmark plugin would."""

    def edit_lint(self, diff_text, claimed_instructions, *, warn_only=False):
        filled = {t: (text or INSTRUCTIONS.get(t, "")) for t, text in claimed_instructions.items()}
        return super().edit_lint(diff_text, filled, warn_only=warn_only)


def _run(tmp_path, monkeypatch, diff, hooks=None, **kw):
    return tm.run_iteration(tmp_path, monkeypatch, gate_basis="legacy", diff=diff,
                            hooks=hooks if hooks is not None else Hooks(), **ARGS, **kw)


def test_copied_instruction_words_reject_at_layer2(tmp_path, monkeypatch) -> None:
    out, _p, rec = _run(tmp_path, monkeypatch, COPIED)
    assert out.reverted and "Layer 2" in out.reason
    lint = [v for v in out.guard_violations if isinstance(v, str) and v.startswith("edit-lint: ")]
    assert lint == ["edit-lint: memory/chrome/SKILL.md: copies claimed instruction text"]
    body = rec["written"]["iter_1_lint.txt"]
    assert body.startswith("reject\nmemory/chrome/SKILL.md: copies claimed instruction text\n")
    assert "memory/chrome/SKILL.md: n-gram 'report lowest loss baseline' from claimed task T1" in body
    assert "n-gram 'print two column copy' from claimed task T2" in body
    # The reasons carry neither the n-gram nor the task id.
    assert not any("T1" in str(v) or "lowest loss" in str(v) for v in lint)


def test_host_paths_reject_and_are_quoted_in_the_report_only(tmp_path, monkeypatch) -> None:
    out, _p, rec = _run(tmp_path, monkeypatch, PATHS)
    assert "edit-lint: memory/calendar/SKILL.md: absolute or home path" in out.guard_violations
    assert "memory/calendar/SKILL.md: path '/home/user/Downloads/invite.ics'" in rec["written"]["iter_1_lint.txt"]


def test_a_generic_procedure_passes_and_the_report_says_clean(tmp_path, monkeypatch) -> None:
    out, _p, rec = _run(tmp_path, monkeypatch, GENERIC)
    assert not any(str(v).startswith("edit-lint") for v in out.guard_violations)
    assert rec["written"]["iter_1_lint.txt"].startswith("clean\n")


def test_the_lint_gets_the_claimed_tasks_only(tmp_path, monkeypatch) -> None:
    hooks = Hooks()
    _out, p, _rec = _run(tmp_path, monkeypatch, COPIED, hooks=hooks)
    assert p._claimed_instructions() == {"T1": "", "T2": ""}       # DarwinX knows no instruction
    assert {tuple(sorted(c)) for _d, c, _w in hooks.lint_calls} == {("T1", "T2")}
    assert all(c == INSTRUCTIONS for _d, c, _w in hooks.lint_calls)   # the plugin looked them up


def test_a_lint_that_raises_rejects(tmp_path, monkeypatch) -> None:
    class Broken(tm.FakeHooks):
        def edit_lint(self, diff_text, claimed_instructions, *, warn_only=False):
            raise RuntimeError("lint down")

    out, _p, _rec = _run(tmp_path, monkeypatch, GENERIC, hooks=Broken())
    assert out.reverted
    assert any("edit-lint: edit_lint crashed: RuntimeError: lint down" == v for v in out.guard_violations)


def test_warn_only_findings_never_reject(tmp_path, monkeypatch) -> None:
    out, p, rec = _run(tmp_path, monkeypatch, _diff("memory/chrome/SKILL.md", ["- The Acme toolbar holds Save."]))
    assert not any(str(v).startswith("edit-lint") for v in out.guard_violations)
    assert rec["written"]["iter_1_lint_warnings.txt"] == "memory/chrome/SKILL.md: names 'Acme'"
    assert p._skill_disclosures == ["memory/chrome/SKILL.md: names 'Acme'"]


def test_default_hooks_leave_layer2_as_main(tmp_path, monkeypatch) -> None:
    out, p, rec = _run(tmp_path, monkeypatch, COPIED + PATHS, hooks=tm.FakeHooks())
    assert not any(str(v).startswith("edit-lint") for v in out.guard_violations)
    assert not any(name.startswith("iter_1_lint") for name in rec["written"])
    assert "_edit_lint" not in p.__dict__ and "_inherited_lint" not in p.__dict__
    assert EvolveHooks().edit_lint(COPIED, {"T1": INSTRUCTIONS["T1"]}) == []
