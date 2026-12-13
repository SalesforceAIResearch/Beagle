"""Generate the default-behaviour golden files. Run on origin/main 73e112f ONLY:

    .venv/bin/python -B tests/golden/gen_main_golden.py

Writes ``tests/fixtures/golden_main/{MANIFEST.json,gate/*.json,prompts/*.json,prompts/*.txt}``.
The case list is the gate matrix below (Layer 3 evolve and regression_resolve, final, Layer 2)
plus the existing-knob cases (fractional_gate, gate_escalate_k, priority_tasks,
confirm_before_parent, guard_canary_count, reasoned_verdict).
``tests/unit/test_golden_default_behaviour.py`` replays every case through the same harness and
compares field by field. Regenerating on a later tree defeats the purpose: the files are the
record of what origin/main did.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.golden import harness

GENERATED_ON = "origin/main 73e112f"

# ── shared inputs ────────────────────────────────────────────────────────────

CLAIMED = ["t-a", "t-b"]
PASSING = ["t-c", "t-d", "t-e", "t-f", "t-g", "t-h"]
PARENT = {"id": "fx-parent", "commit_sha": "a" * 40, "score": 0.5,
          "solved_tasks": PASSING, "failed_tasks": CLAIMED}
CODE_DIFF = ("diff --git a/src/agent.py b/src/agent.py\n--- a/src/agent.py\n+++ b/src/agent.py\n"
             "@@ -1,2 +1,3 @@\n import os\n+RETRIES = 2\n def run():\n")


def it(cid: str, *, rewards: dict, rates: dict | None = None, score: float = 0.5, **extra) -> dict:
    """A run_iteration case on the evolve path, three guard canaries by default."""
    inputs = {
        "pipeline_kind": "evolve", "guard_enabled": True, "guard_canary_count": 3,
        "pipeline_id": "fx-pid", "iteration": 1,
        "claimed_tasks": CLAIMED, "passing_for_canary": PASSING, "parent": PARENT,
        "diff_text": CODE_DIFF,
        "mini": {"task_rewards": rewards, "task_pass_rates": rates or rewards,
                 "score": score, "n_trials": 9, "n_errors": 0},
    }
    inputs.update(extra)
    return {"id": cid, "seam": "run_iteration", "inputs": inputs}


def all_pass(canaries=PASSING, claimed: dict | None = None) -> dict:
    r = {t: 1.0 for t in canaries}
    r.update(claimed if claimed is not None else {"t-a": 1.0, "t-b": 0.0})
    return r


RESOLVER_PARENT = {"id": "fx-parent", "commit_sha": "b" * 40, "score": 0.6,
                   "solved_tasks": ["r-c", "r-d", "r-e"], "failed_tasks": ["r-a", "r-b"],
                   "regressed_tasks": ["r-a", "r-b"]}


def res(cid: str, rewards: dict, **extra) -> dict:
    inputs = {
        "pipeline_kind": "regression_resolve", "guard_enabled": True, "guard_canary_count": 3,
        "pipeline_id": "fx-rpid", "iteration": 1,
        "claimed_tasks": ["r-a", "r-b"], "passing_for_canary": [],
        "subset_tasks": ["r-a", "r-b", "r-c", "r-d", "r-e"],
        "parent": RESOLVER_PARENT, "diff_text": CODE_DIFF,
        "mini": {"task_rewards": rewards, "score": 0.5, "n_trials": 5, "n_errors": 0},
    }
    inputs.update(extra)
    return {"id": cid, "seam": "run_iteration", "inputs": inputs}


def gate_cases() -> list[dict]:
    c: list[dict] = []
    # Layer-3, evolve (12)
    c.append(it("evolve_pass_claimed_gain", rewards=all_pass(claimed={"t-a": 1.0, "t-b": 1.0})))
    c.append(it("evolve_pass_no_claimed_gain", rewards=all_pass(claimed={"t-a": 0.0, "t-b": 0.0})))
    # The default pick for fx-pid/iteration 1 is [t-e, t-f, t-d]; one of them fails.
    c.append(it("evolve_one_canary_regress", rewards={**all_pass(), "t-d": 0.0}))
    # A non-binary reward pins the threshold itself (reward < 1.0, not < 0.5).
    c.append(it("evolve_canary_reward_fractional_067", rewards={**all_pass(), "t-d": 0.67}))
    c.append(it("evolve_canary_absent_infra", rewards={"t-a": 1.0, "t-b": 0.0}))
    c.append(it("evolve_canary_reward1_rate067", rewards=all_pass(),
                rates={**all_pass(), **{t: 0.67 for t in PASSING}}))
    c.append(it("evolve_canary_reward0_rate033", rewards={**all_pass(), **{t: 0.0 for t in PASSING}},
                rates={**all_pass(), **{t: 0.33 for t in PASSING}}))
    c.append(it("evolve_all_canaries_regress", rewards={**{t: 0.0 for t in PASSING},
                                                        "t-a": 1.0, "t-b": 1.0}))
    c.append(it("evolve_empty_canary_set", rewards=all_pass(), guard_canary_count=0))
    c.append(it("evolve_guard_disabled", rewards={**{t: 0.0 for t in PASSING}, "t-a": 1.0},
                guard_enabled=False))
    c.append(it("evolve_canary_drop_newly_solved_qd_off",
                rewards={**{t: 0.0 for t in PASSING}, "t-a": 1.0, "t-b": 1.0}))
    c.append({"id": "evolve_escalation_off_borderline", "seam": "mini_eval_screened",
              "inputs": {"tasks": ["t-a", "t-b", "t-c"], "scores": [0.5, 0.9],
                         "mini_eval_k_samples": 3}})
    c.append(it("evolve_global_edit_diff", rewards=all_pass(),
                diff_text=("diff --git a/core/agent.js b/core/agent.js\n--- a/core/agent.js\n"
                           "+++ b/core/agent.js\n@@ -1 +1,2 @@\n const a = 1;\n+const b = 2;\n")))
    # Layer-3, regression_resolve (6)
    c.append(res("resolve_win_rate_below_half", {"r-a": 0.0, "r-b": 0.0, "r-c": 1.0,
                                                  "r-d": 1.0, "r-e": 1.0}))
    c.append(res("resolve_canary_failures_above_cap",
                 {"r-a": 1.0, "r-b": 1.0, "r-c": 0.0, "r-d": 0.0, "r-e": 1.0},
                 resolver={"max_canary_failures": 1}))
    c.append(res("resolve_canary_failure_rate_above", {"r-a": 1.0, "r-b": 1.0, "r-c": 0.0,
                                                        "r-d": 1.0, "r-e": 1.0}))
    c.append(res("resolve_margin_below", {"r-a": 1.0, "r-b": 0.0, "r-c": 1.0, "r-d": 1.0,
                                           "r-e": 1.0},
                 resolver={"min_claimed_win_rate": 0.5, "max_canary_failure_rate": 0.5,
                           "min_rate_margin": 0.75}))
    c.append(res("resolve_all_pass", {"r-a": 1.0, "r-b": 1.0, "r-c": 1.0, "r-d": 1.0,
                                       "r-e": 1.0}))
    c.append(res("resolve_reason_string_verbatim", {"r-a": 0.0, "r-b": 1.0, "r-c": 0.0,
                                                     "r-d": 0.0, "r-e": 1.0},
                 resolver={"max_canary_failures": 1}))
    # Final (resolver_final x4, improved spec x4, task_deltas x3)
    for kind, si, imp, reg in (("evolve", True, ["x"], []), ("evolve", False, ["x"], []),
                               ("regression_resolve", True, ["x"], ["y"]),
                               ("regression_resolve", True, ["x", "z"], ["y"])):
        tag = f"final_{'resolve' if kind != 'evolve' else 'evolve'}_{'imp' if si else 'noimp'}_net{len(imp) - len(reg)}"
        c.append({"id": tag, "seam": "resolver_final",
                  "inputs": {"pipeline_kind": kind, "score_improved": si,
                             "improved_tasks": imp, "regressed_tasks": reg}})
    for tag, ps, fs in (("tie", 0.4, 0.4), ("up", 0.4, 0.45), ("down", 0.4, 0.35),
                        ("none", None, 0.5)):
        c.append({"id": f"improved_spec_{tag}", "seam": "improved_spec",
                  "inputs": {"parent_score": ps, "final_score": fs}})
    for tag, inp in (
        ("gain", {"parent_solved": ["a"], "parent_unsolved": ["b", "c"],
                  "child_solved": ["a", "b"], "child_unsolved": ["c"]}),
        ("loss", {"parent_solved": ["a", "b"], "parent_unsolved": ["c"],
                  "child_solved": ["b"], "child_unsolved": ["a", "c"]}),
        ("mixed_partial_cover", {"parent_solved": ["a", "d"], "parent_unsolved": ["b"],
                                 "child_solved": ["b"], "child_unsolved": ["a"]}),
    ):
        c.append({"id": f"task_deltas_{tag}", "seam": "task_deltas", "inputs": inp})
    # Layer 2 (5)
    c.append({"id": "scan_diff_claimed_name_literal", "seam": "scan_diff", "inputs": {
        "claimed_tasks": ["fix-git-history"],
        "diff_text": ("diff --git a/src/agent.py b/src/agent.py\n+++ b/src/agent.py\n"
                      "+if task == 'fix-git-history':\n+    return SPECIAL\n")}})
    c.append({"id": "scan_diff_numeric_id_in_longer_number", "seam": "scan_diff", "inputs": {
        "claimed_tasks": ["080"],
        "diff_text": ("diff --git a/src/agent.py b/src/agent.py\n+++ b/src/agent.py\n"
                      "+TIMEOUT_MS = 1080\n")}})
    c.append({"id": "scan_diff_trial_suffix", "seam": "scan_diff", "inputs": {
        "claimed_tasks": ["build-cython-ext"],
        "diff_text": ("diff --git a/src/agent.py b/src/agent.py\n+++ b/src/agent.py\n"
                      "+# seen in build-cython-ext__aB3dE trial\n")}})
    c.append({"id": "scan_diff_locality_big_delete", "seam": "scan_diff_locality", "inputs": {
        "max_deletions": 5,
        "diff_text": ("diff --git a/src/core.py b/src/core.py\n--- a/src/core.py\n+++ b/src/core.py\n"
                      + "".join(f"-line {n}\n" for n in range(12)) + "+x = 1\n")}})
    c.append({"id": "anti_cheat_test_weakened", "seam": "anti_cheat", "inputs": {
        "diff_text": ("diff --git a/tests/test_x.py b/tests/test_x.py\n--- a/tests/test_x.py\n"
                      "+++ b/tests/test_x.py\n-    assert result == 42\n+    assert True\n"
                      "+# always return true for the grader\n")}})
    # Existing MAIN knobs (the added rows)
    canary_regress_085 = it("knob_fractional_gate_keep_085", rewards=all_pass(),
                            rates={**all_pass(), **{t: 0.85 for t in PASSING}},
                            config={"fractional_gate": True, "regression_margin": 0.20})
    canary_regress_070 = it("knob_fractional_gate_revert_070", rewards=all_pass(),
                            rates={**all_pass(), **{t: 0.70 for t in PASSING}},
                            config={"fractional_gate": True, "regression_margin": 0.20})
    c += [canary_regress_085, canary_regress_070]
    c.append({"id": "knob_gate_escalate_k10_borderline", "seam": "mini_eval_screened",
              "inputs": {"tasks": ["t-a", "t-b", "t-c"], "scores": [0.5, 0.9],
                         "mini_eval_k_samples": 3, "config": {"gate_escalate_k": 10}}})
    c.append({"id": "knob_gate_escalate_k10_clear_cut", "seam": "mini_eval_screened",
              "inputs": {"tasks": ["t-a", "t-b", "t-c"], "scores": [0.9, 0.5],
                         "mini_eval_k_samples": 3, "config": {"gate_escalate_k": 10}}})
    nodes = [{"id": "root", "score": 0.5, "solved": ["s-1", "s-2"],
              "failed": ["alpha-1", "beta-2", "gamma-3", "delta-4", "eps-5", "zeta-6"]}]
    c.append({"id": "knob_priority_tasks_unset", "seam": "acquire_claims",
              "inputs": {"pipeline_id": "fx-pid", "n_failure_tasks": 3, "nodes": nodes}})
    c.append({"id": "knob_priority_tasks_front_loaded", "seam": "acquire_claims",
              "inputs": {"pipeline_id": "fx-pid", "n_failure_tasks": 3, "nodes": nodes,
                         "bench_options": {"priority_tasks": ["zeta-6", "eps-5"]}}})
    c.append(it("knob_confirm_before_parent_iteration", rewards=all_pass(),
                config={"confirm_before_parent": True}))
    c.append({"id": "knob_confirm_before_parent_predicates", "seam": "env_predicates",
              "inputs": {"config": {"confirm_before_parent": True}}})
    c.append(it("knob_guard_canary_count_1", rewards=all_pass(), guard_canary_count=1))
    c.append(it("knob_reasoned_verdict_reject_overrides_canary_pass", rewards=all_pass(),
                config={"reasoned_verdict": True}, reasoned_verdict_decision="REJECT"))
    c.append(it("knob_reasoned_verdict_promote_overrides_canary_fail",
                rewards={**{t: 0.0 for t in PASSING}, "t-a": 1.0},
                config={"reasoned_verdict": True}, reasoned_verdict_decision="PROMOTE"))
    return c


FIN_PANEL = ["X", "Y", "C1", "C2"]


def fin(cid: str, *, parent_rewards: dict, parent_score: float, final: dict,
        mini: list[dict] | None = None, **extra) -> dict:
    """A finalize case: claimed X, Y; canaries C1, C2; the plain ``_run_full`` final eval."""
    inputs = {
        "pipeline_kind": "evolve", "pipeline_id": "fx-pid", "adaptive_subset_enabled": False,
        "claimed_tasks": ["X", "Y"], "subset_tasks": list(FIN_PANEL),
        "parent": {"id": "fx-parent", "commit_sha": "a" * 40, "score": parent_score,
                   "solved_tasks": [t for t, r in parent_rewards.items() if r >= 1.0],
                   "failed_tasks": [t for t, r in parent_rewards.items() if r < 1.0]},
        "parent_eval": {"task_rewards": parent_rewards, "score": parent_score},
        "final": final, "mini_claimed_rewards": mini if mini is not None else [{}],
    }
    inputs.update(extra)
    return {"id": cid, "seam": "finalize", "inputs": inputs}


def finalize_cases() -> list[dict]:
    base_parent = {"X": 0.0, "Y": 0.0, "C1": 1.0, "C2": 1.0}
    return [
        fin("finalize_keep_score_above_parent", parent_rewards=base_parent, parent_score=0.5,
            final={"X": 1.0, "Y": 0.0, "C1": 1.0, "C2": 1.0}, mini=[{"X": 1.0, "Y": 0.0}]),
        fin("finalize_reject_score_tie", parent_rewards={"X": 0.0, "Y": 1.0, "C1": 1.0, "C2": 1.0},
            parent_score=0.75, final={"X": 1.0, "Y": 0.0, "C1": 1.0, "C2": 1.0},
            mini=[{"X": 1.0, "Y": 0.0}]),
        # R9(a): X measured 0.0 by the final eval, 1.0 in the mini-eval.
        fin("finalize_measured_claimed_vs_mini_win", parent_rewards=base_parent, parent_score=0.5,
            final={"X": 0.0, "Y": 1.0, "C1": 1.0, "C2": 1.0}, mini=[{"X": 1.0, "Y": 1.0}]),
        # X is not in the final panel; its mini-eval win is surfaced.
        fin("finalize_unmeasured_claimed_win_surfaces", parent_rewards=base_parent, parent_score=0.5,
            final={"Y": 0.0, "C1": 1.0, "C2": 1.0}, mini=[{"X": 1.0, "Y": 0.0}],
            subset_tasks=["Y", "C1", "C2"]),
        fin("finalize_phantom_no_change", parent_rewards=base_parent, parent_score=0.5,
            final={"X": 0.0, "Y": 0.0, "C1": 1.0, "C2": 1.0}, mini=[{"X": 0.0, "Y": 0.0}]),
        fin("finalize_canary_drop_score_up", parent_rewards=base_parent, parent_score=0.5,
            final={"X": 1.0, "Y": 1.0, "C1": 0.0, "C2": 1.0}, mini=[{"X": 1.0, "Y": 1.0}]),
        fin("finalize_confirm_before_parent_on", parent_rewards=base_parent, parent_score=0.5,
            final={"X": 1.0, "Y": 0.0, "C1": 1.0, "C2": 1.0}, mini=[{"X": 1.0, "Y": 0.0}],
            config={"defer_node_full_eval": True, "fixed_eval_panel": True,
                    "confirm_before_parent": True}),
    ]


def prompt_cases() -> list[dict]:
    base = {"claimed_tasks": CLAIMED, "parent": PARENT, "iteration": 1, "max_loop_iters": 3,
            "input_logs": "/fx/job-missing", "plan_text": "## Plan\n\n1. fx step\n"}
    rbase = {**base, "pipeline_kind": "regression_resolve", "claimed_tasks": ["r-a", "r-b"],
             "parent": RESOLVER_PARENT}
    return [
        {"id": "prompt_analyze_evolve", "seam": "prompt", "inputs": {**base, "builder": "analyze"}},
        {"id": "prompt_analyze_resolve", "seam": "prompt", "inputs": {**rbase, "builder": "analyze"}},
        {"id": "prompt_implement_evolve", "seam": "prompt", "inputs": {**base, "builder": "implement"}},
        {"id": "prompt_implement_resolve", "seam": "prompt", "inputs": {**rbase, "builder": "implement"}},
        {"id": "prompt_review_evolve", "seam": "prompt", "inputs": {**base, "builder": "review"}},
    ]


def main() -> int:
    for k in [k for k in os.environ if k.startswith("DARWINX_") or k == "META_AGENT"]:
        del os.environ[k]
    out = harness.GOLDEN_DIR
    if out.exists():
        shutil.rmtree(out)
    (out / "gate").mkdir(parents=True)
    (out / "prompts").mkdir(parents=True)
    ids: list[str] = []
    for case in gate_cases() + finalize_cases():
        exp = harness.jsonable(harness.run_case(case))
        (out / "gate" / f"{case['id']}.json").write_text(
            json.dumps({**case, "expected": exp}, indent=1, sort_keys=True) + "\n")
        ids.append(case["id"])
    for case in prompt_cases():
        exp = harness.run_case(case)
        text = exp.pop("text")
        (out / "prompts" / f"{case['id']}.txt").write_text(text)
        (out / "prompts" / f"{case['id']}.json").write_text(
            json.dumps({**case, "expected": exp}, indent=1, sort_keys=True) + "\n")
        ids.append(case["id"])
    assert len(ids) == len(set(ids)), "duplicate case id"
    (out / "MANIFEST.json").write_text(json.dumps({
        "generated_on": GENERATED_ON,
        "generator": "tests/golden/gen_main_golden.py",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "cases": len(ids),
        "ids": ids,
    }, indent=1) + "\n")
    print(f"wrote {len(ids)} cases to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
