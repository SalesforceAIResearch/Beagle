"""R39 A: the SKILL.md lint rules are rendered into the analyze/implement prompts from the lint constants."""
from __future__ import annotations

import re
from pathlib import Path

import jinja2
import pytest

from beagle.algorithms.darwinx.vendor.gate import anti_cheat
from beagle.benchmarks.osworld_v2 import edit_lint as el

PROMPTS = Path(el.__file__).parent / "prompts"


def _core(alt: str) -> str:
    """A regex alternative with its syntax stripped (computed here, not by the module)."""
    s = re.sub(r"\(\?![^)]*\)", "", alt)
    for token in ("\\b", "[sd]?", "s?"):
        s = s.replace(token, "")
    return s.replace("\\(", "(").replace("\\.", ".").replace(".*", "...")


def _words(pattern: str) -> set[str]:
    stripped = re.sub(r"\(\?![^)]*\)", "", pattern)
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9]+", stripped.replace("\\b", " ").replace("\\s", " "))}


def test_block_states_every_grader_word_run_path_and_hardcode_term() -> None:
    block = el.lint_rules_block()
    for alt in el._MEMORY_RE.pattern.split("|"):
        assert _core(alt) in block, alt
    for alt in el._RUN_PATH_RE.pattern.split("|"):
        assert _core(alt) in block, alt
    lowered = block.lower()
    for word in _words(anti_cheat._HARDCODE_RE.pattern):
        assert word in lowered, word
    assert f"No {el.COPY_NGRAM_N} consecutive content words" in block
    assert "trace's restatement" in block
    for noun in el.CHECKER_TOOL_NOUNS:
        assert noun in block
    assert f"{el.SPAN_LITERAL_MIN}+ characters" in block and f"{el.SPAN_SENTENCE_MIN}+" in block
    assert "memory/SEEN.json" in block and "memory/HELDOUT.json" in block and "PROVENANCE.json" in block
    assert "`0NN`" in block and '"0.075"' in block


def test_changing_a_constant_changes_the_block(monkeypatch) -> None:
    before = el.lint_rules_block()
    monkeypatch.setattr(el, "COPY_NGRAM_N", 5)
    monkeypatch.setattr(el, "_MEMORY_RE", re.compile(el._MEMORY_RE.pattern + r"|\bmarkscheme\b", re.I))
    monkeypatch.setattr(el, "_RUN_PATH_RE", re.compile(el._RUN_PATH_RE.pattern + r"|episodes/"))
    monkeypatch.setattr(el, "CHECKER_TOOL_NOUNS", el.CHECKER_TOOL_NOUNS + ("lint",))
    monkeypatch.setattr(anti_cheat, "_HARDCODE_RE", re.compile(r"(\bzzanswer\b|tb2)", re.I))
    after = el.lint_rules_block()
    assert after != before
    assert "No 5 consecutive content words" in after
    assert "`markscheme`" in after and "`episodes/`" in after and "syntax, lint:" in after
    assert "zzanswer" in after and "GROUND_TRUTH" not in after


@pytest.mark.parametrize("name", ["analyze.md", "implement.md"])
def test_both_templates_render_the_block(name) -> None:
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(PROMPTS)))   # other vars: empty
    text = env.get_template(name).render(lint_rules_block=el.lint_rules_block())
    assert el.lint_rules_block() in text
    assert text.index("## SKILL.md text rules") < text.index("Examples, for a made-up instruction")
    # Merged code: DarwinX fills the slot from hooks.lint_rules_text, which is this block.
    src = Path(el.__file__).parents[2] / "algorithms/darwinx/vendor/evolve/pipeline.py"
    assert 'ctx["lint_rules_block"] = self._lint_rules_text()' in src.read_text()
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    assert OSWorldEvolveHooks().lint_rules_text(PROMPTS) == el.lint_rules_block()


