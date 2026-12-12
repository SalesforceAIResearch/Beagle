"""Replay the origin/main golden cases: the default gate verdicts and proposer prompts must not move.

The fixtures under ``tests/fixtures/golden_main/`` were written by
``tests/golden/gen_main_golden.py`` on origin/main 73e112f, before any other change on this
branch. Each case is replayed through the same harness (``tests/golden/harness.py``) with every
``DARWINX_*`` key and ``META_AGENT`` cleared and only the case's own config applied. The stub
set is the MAIN set of FLAG_PLAN §E.1 and nothing else; there is no xfail list.

Known divergences of the osworld-v2 branch (bf2fedc), measured by replaying these files on a
copy of that tree with every new field unset: 31 of 51 cases fail. They are listed for the
reviewer, not encoded as expected failures; each is why that behaviour has to land behind a field
whose default reproduces MAIN:

* 24 run_iteration / resolver cases: ``_run_iteration`` reads ``memory/HELDOUT.json`` through
  git (osworld_v2 ``seen.py``) before the gate runs, so the iteration raises on a tree without
  one. Behind it, by reading (FLAG_PLAN §E.4), the gate itself differs: a canary fails on
  ``mean < parent k-sample mean - margin`` rather than ``reward < 1.0``; a non-resolver node goes
  through the skill/code/env gate and needs a claimed task to rise by >= 0.10 (so
  evolve_pass_no_claimed_gain reverts); the reasoned verdict is consulted only on that path
  (commit 8f3df07); the final keep uses the claimed-means rule, not ``score > parent``.
* 5 prompt cases: the builders read ``_env_node`` / ``_code_node`` (new state), and the analyze
  prompt always appends the teacher, failing-trace and self-contrast blocks
  (self_contrast_traces defaults to True there).
* knob_gate_escalate_k10_borderline: the borderline re-run at k=10 does not happen (one
  ``_run_mini_eval`` call, not two); ``gate_escalate_k`` also has a second meaning there (extra
  samples per tripped canary).
* scan_diff_numeric_id_in_longer_number: a claimed id matches as a whole token, so ``080``
  inside ``1080`` is no longer a violation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.golden import harness

GOLDEN = harness.GOLDEN_DIR
MANIFEST = json.loads((GOLDEN / "MANIFEST.json").read_text())


def _cases() -> list[Path]:
    paths = sorted((GOLDEN / "gate").glob("*.json")) + sorted((GOLDEN / "prompts").glob("*.json"))
    return paths


def test_manifest_lists_every_case_file() -> None:
    ids = sorted(p.stem for p in _cases())
    assert ids == sorted(MANIFEST["ids"])
    assert MANIFEST["cases"] == len(ids)
    assert MANIFEST["generated_on"] == "origin/main 73e112f"


@pytest.mark.parametrize("path", _cases(), ids=lambda p: p.stem)
def test_golden_case_replays(path: Path) -> None:
    case = json.loads(path.read_text())
    got = harness.run_case(case)
    if case["seam"] == "prompt":
        text = got.pop("text")
        want_text = (path.with_suffix(".txt")).read_text()
        assert text == want_text, f"{case['id']}: rendered prompt differs from the golden text"
    got = harness.jsonable(got)
    if case["seam"] == "run_iteration":
        # The proposer calls first, by name: a moved call site reads as such, not as a dict diff.
        assert got.pop("meta_agent_calls") == case["expected"]["meta_agent_calls"], (
            f"{case['id']}: meta_agent.run calls differ from origin/main")
        assert got == {k: v for k, v in case["expected"].items() if k != "meta_agent_calls"}
    else:
        assert got == case["expected"]


def test_every_run_iteration_case_pins_the_proposer_calls() -> None:
    """Each run_iteration fixture records MAIN's three proposer calls, in order, as passed."""
    cases = [json.loads(p.read_text()) for p in _cases()]
    runs = [c for c in cases if c["seam"] == "run_iteration"]
    assert runs
    for case in runs:
        calls = case["expected"]["meta_agent_calls"]
        assert [c["stage"] for c in calls] == ["analyze", "implement", "review"], case["id"]
        assert [c["timeout"] for c in calls] == [11, 12, 13], case["id"]
        assert [c["plan_mode"] for c in calls] == [True, False, False], case["id"]
        for c in calls:
            assert c["workspace"] == "/fx/wt" and c["model"] == "fx-model", case["id"]
            assert c["effort"] == "fx-effort" and "command_prefix" not in c, case["id"]
            assert c["log_path"].startswith("<tmp>/cursor/iter_"), case["id"]
    assert not any("meta_agent_calls" in c["expected"] for c in cases
                   if c["seam"] != "run_iteration")


def test_meta_agent_call_record_normalises_paths(tmp_path: Path) -> None:
    call = harness._meta_agent_call(
        ("abc",), {"workspace": tmp_path / "wt", "log_path": tmp_path / "cursor" / "select.log",
                   "model": "m", "plan_mode": True, "timeout_s": 5, "reasoning_effort": "high",
                   "command_prefix": ["sudo", "x"], "sandbox": True}, tmp_path)
    assert call == {"stage": "select", "workspace": "<tmp>/wt", "log_path": "<tmp>/cursor/select.log",
                    "model": "m", "plan_mode": True, "effort": "high", "timeout": 5,
                    "prompt_len": 3, "command_prefix": ["sudo", "x"], "other_kwargs": ["sandbox"]}


def test_no_darwinx_env_leaks_out_of_a_case() -> None:
    import os
    before = {k: v for k, v in os.environ.items() if k.startswith("DARWINX_")}
    harness.run_case(json.loads((GOLDEN / "gate" / "knob_gate_escalate_k10_borderline.json")
                                .read_text()))
    after = {k: v for k, v in os.environ.items() if k.startswith("DARWINX_")}
    assert before == after


def test_stub_tables_are_spelled_out() -> None:
    """Every seam's stub/spy allowance, literally: a stub added later shows up in this diff."""
    assert harness._STUBBED == (
        "worktree.head_sha", "worktree.commits_since", "worktree.diff_against",
        "worktree.reset_to", "meta_agent.run",
        "_render_analyze_prompt", "_render_implement_prompt", "_render_review_prompt",
        "_save_prompt", "_effort_append", "_persist_iteration_outcome", "_iteration_input_logs",
        "_read_test_outputs", "_archive_mini_eval_result", "_heartbeat_during_eval",
        "_run_mini_eval_screened", "tree.append_commits", "tree.get_node",
    )
    assert harness._STUBBED_FINALIZE == (
        "tree.update_pipeline", "tree.heartbeat", "tree.update_node",
        "tree.copy_latest_node_eval", "tree.upsert_node_eval", "tree.get_node",
        "worktree.head_sha", "worktree.reset_to",
        "_run_full", "eval_runner.run_full_avg_k", "eval_runner.run_subset",
        "_archive_final_eval_job_if_small", "_heartbeat_during_eval", "_push_child_branch",
        "_mark_done", "_record_experiences_from_eval", "_auto_report",
    )
    assert harness._SPIED_RUN_ITERATION == ("_mixture_floor_allows",)
    assert harness._STUBBED_REASONED_VERDICT == ("reasoned_verdict.decide",)
    assert harness._STUBBED_MINI_EVAL_SCREENED == ("_run_mini_eval",)
    assert harness._SPIED_ACQUIRE_CLAIMS == ("pool.pick_and_claim",)


def test_a_seam_that_patches_outside_its_table_fails() -> None:
    import types

    patch = harness.Patcher()
    mod = types.ModuleType("evolve.worktree")
    mod.head_sha = lambda: None
    obj = types.SimpleNamespace(_run_full=None, _extra=None)
    patch.set(mod, "head_sha", None)
    patch.set(obj, "_run_full", None)
    assert patch.names == ["worktree.head_sha", "_run_full"]
    patch.check("finalize", harness._STUBBED_FINALIZE)
    patch.set(obj, "_extra", None)
    with pytest.raises(AssertionError, match=r"\['_extra'\]"):
        patch.check("finalize", harness._STUBBED_FINALIZE)
    patch.undo()
