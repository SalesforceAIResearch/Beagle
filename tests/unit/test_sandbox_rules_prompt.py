"""``proposer_sandbox`` states its rules in the analyze / implement prompts (CLAUDE.md: a rule
that rejects a candidate is also shown to the proposer). The block is appended iff the flag is
on, and its read rules agree with ``sandbox.deny_reason``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.golden import harness
from tests.unit import sandbox_support as ss

from evolve import lineage_files, sandbox  # noqa: E402 — importable after sandbox_support

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_main" / "prompts"


def _render(case: str, tmp_path: Path, **inputs) -> str:
    inp = {**json.loads((FIXTURES / f"{case}.json").read_text())["inputs"], **inputs}
    return harness.prompt(inp, tmp_path)["text"]


@pytest.mark.parametrize("case", ["prompt_analyze_evolve", "prompt_implement_evolve"])
def test_block_is_appended_iff_proposer_sandbox(tmp_path, case) -> None:
    off = _render(case, tmp_path / "off")
    unset = _render(case, tmp_path / "unset", proposer_sandbox=False)
    on = _render(case, tmp_path / "on", proposer_sandbox=True)
    assert "## Sandbox rules" not in off and off == unset
    assert on.startswith(off) and on[len(off):] == sandbox.sandbox_rules_block(
        [""], [lineage_files.SEEN_NAME, lineage_files.HELDOUT_NAME, lineage_files.PROVENANCE_NAME])


def test_review_prompt_has_no_block(tmp_path) -> None:
    assert "## Sandbox rules" not in _render("prompt_review_evolve", tmp_path, proposer_sandbox=True)


def test_block_text_agrees_with_the_reads_check() -> None:
    block = sandbox.sandbox_rules_block(["memory"], ["SEEN.json", "HELDOUT.json", "PROVENANCE.json"])
    # Every fixed deny category the reads audit applies is named in the prompt ...
    for name in sandbox._DENY_NAMES:
        assert f"`{name}`" in block
    for token in ("`task_*.py`", "`results/`", "`/proc/self`", "`/proc/thread-self`",
                  "`/proc/<pid>/environ`", "hidden or covered path", "ends the iteration",
                  "workspace is a copy", "`context/`"):
        assert token in block
    # ... and each example the prompt names is in fact denied.
    for path in ("/proc/self/status", "/proc/thread-self/environ", "/proc/42/environ",
                 "/x/eval.log", "/x/result.json", "/x/task_7.py", "/x/results/run/a.txt"):
        assert sandbox.deny_reason(path) is not None, path
    hidden = ss.policy()
    assert sandbox.deny_reason(f"{ss.HIDE[0]}/x.py", hidden).startswith("hidden:")
    assert "Edit files only under `memory/`." in block
    assert "`SEEN.json`, `HELDOUT.json`, `PROVENANCE.json` files belong to the pipeline" in block


def test_block_names_no_benchmark() -> None:
    block = sandbox.sandbox_rules_block(["memory", "harness/"], ["SEEN.json"]).lower()
    for word in ("osworld", "harbor", "swe", "webarena", "/home/"):
        assert word not in block


def test_edit_roots_follow_the_skill_root_and_the_lane(tmp_path) -> None:
    from types import SimpleNamespace
    pipe = ss.stage_pipe(tmp_path, tmp_path / "monet", hooks=ss.SandboxHooks(lanes=ss.LANES))
    pipe._env_node, pipe._code_node = False, False
    assert "Edit files only under `memory/`." in pipe._sandbox_rules_block()
    pipe.cfg = SimpleNamespace(**{**vars(pipe.cfg), "skill_rate": 0.0})       # a code node
    pipe._code_node = True
    assert "Edit files only under `memory/`, `harness/`." in pipe._sandbox_rules_block()
    pipe.cfg = SimpleNamespace(**{**vars(pipe.cfg), "skill_rate": None, "env_rate": 1.0})
    pipe._code_node, pipe._env_node = False, True                             # an env node
    assert "Edit files only under `memory/`, `env/`." in pipe._sandbox_rules_block()
    pipe.cfg = SimpleNamespace(**{**vars(pipe.cfg), "proposer_sandbox": False})
    assert pipe._sandbox_rules_block() == ""
