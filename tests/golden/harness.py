"""Drive DarwinX's default gate and prompt code from fixed inputs, with no repo, worktree or LLM.

Shared by the generator (``gen_main_golden.py``, run once on origin/main 73e112f) and the
replay test (``tests/unit/test_golden_default_behaviour.py``). One function per seam takes a
case's ``inputs`` dict and returns the observed outputs as plain JSON data; the generator
stores that as ``expected``, and the replay compares it field by field.

Seams:

* ``run_iteration``: the whole ``SelfEvolvePipeline._run_iteration`` (the Layer-2 scan,
  canary pick, the Layer-3 canary verdict and accept/revert). The stubs are exactly the MAIN
  set in FLAG_PLAN §E.1 (see ``_STUBBED`` below): proposer stages, git, DB writes, eval
  archiving and the mini-eval job itself. The verdict code runs unstubbed.
* ``mini_eval_screened``: ``_run_mini_eval_screened`` with ``_run_mini_eval`` recorded, for the
  escalation knob (``gate_escalate_k``).
* ``acquire_claims``: ``_acquire_claimed_tasks`` on a seeded sqlite DB, with
  ``pool.pick_and_claim`` spied on (pass-through), for ``priority_tasks``.
* pure parts: ``resolver_final``, ``improved_spec``, ``task_deltas``, ``scan_diff``,
  ``scan_diff_locality``, ``anti_cheat``, ``env_predicates``.
* ``prompt``: ``_render_analyze_prompt`` / ``_render_implement_prompt`` /
  ``_render_review_prompt`` with fixed fake ``/fx/`` paths.

``cfg`` is a SimpleNamespace built from PipelineConfig's *declared* defaults (fields with a plain
default; factories and required fields get fixed fake values) overlaid with the case's inputs. So a
field added later is exercised at its declared default by the replay, with no per-field stub.
PipelineConfig itself is never instantiated (its factories read run config and env).

Config knobs are given as DarwinXConfig field names (``inputs["config"]``) and translated with
``DarwinXConfig.to_driver_env()``; ``priority_tasks`` is a benchmark option and goes through
``_launch.prepare_task_subset_env``. Every ``DARWINX_*`` key and ``META_AGENT`` are cleared
before a case and restored after it.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "tests" / "fixtures" / "golden_main"

# The §E.1 stub table, by name. The replay must not stub anything else.
_STUBBED = (
    "worktree.head_sha", "worktree.commits_since", "worktree.diff_against", "worktree.reset_to",
    "meta_agent.run",
    "_render_analyze_prompt", "_render_implement_prompt", "_render_review_prompt",
    "_save_prompt", "_effort_append", "_persist_iteration_outcome", "_iteration_input_logs",
    "_read_test_outputs", "_archive_mini_eval_result", "_heartbeat_during_eval",
    "_run_mini_eval_screened", "tree.append_commits", "tree.get_node",
)

_LOG = logging.getLogger("golden")


# ── import + environment ──────────────────────────────────────────────────────

def modules() -> SimpleNamespace:
    """The vendored modules, imported the way the launcher arranges them (top-level ``evolve``)."""
    old = os.environ.get("PYTHONPATH")
    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    if old is None:
        os.environ.pop("PYTHONPATH", None)
    else:
        os.environ["PYTHONPATH"] = old
    from evolve import generalization, meta_agent, pipeline, pool, reasoned_verdict, tree, worktree
    from gate import anti_cheat
    return SimpleNamespace(pl=pipeline, generalization=generalization, pool=pool, tree=tree,
                           worktree=worktree, meta_agent=meta_agent, rv=reasoned_verdict,
                           anti_cheat=anti_cheat)


def _cleared_keys() -> list[str]:
    return [k for k in os.environ if k.startswith("DARWINX_") or k == "META_AGENT"]


@contextlib.contextmanager
def case_env(config: dict | None = None, bench_options: dict | None = None) -> Iterator[dict]:
    """Clear every DARWINX_* key and META_AGENT, apply the case's config, restore afterwards."""
    saved = dict(os.environ)
    try:
        for k in _cleared_keys():
            del os.environ[k]
        applied: dict[str, str] = {}
        if config:
            from beagle.algorithms.darwinx.config import DarwinXConfig
            applied.update(DarwinXConfig(**config).to_driver_env())
            os.environ.update(applied)
        if bench_options:
            from beagle.algorithms.darwinx._launch import prepare_task_subset_env
            rc = SimpleNamespace(benchmark=SimpleNamespace(exclude_task_ids=None,
                                                           options=dict(bench_options)))
            applied.update(prepare_task_subset_env(rc))
        yield applied
    finally:
        os.environ.clear()
        os.environ.update(saved)


class Patcher:
    """setattr with undo; the generator is not a pytest test, so no monkeypatch."""

    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any]] = []

    def set(self, obj: Any, name: str, value: Any) -> None:
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self) -> None:
        while self._undo:
            obj, name, value = self._undo.pop()
            setattr(obj, name, value)


# ── pipeline object ──────────────────────────────────────────────────────────

# PipelineConfig fields without a plain declared default (a default_factory, or required), and
# properties the pipeline reads off cfg (meta_model, the stage timeouts): fixed fake values. The
# factories read run config and env, which is why PipelineConfig is never instantiated here.
_UNDECLARED = {
    "campaign": "fx-campaign", "reports_root": Path("/fx/reports"), "repo_root": Path("/fx/repo"),
    "config_path": Path("/fx/config.yaml"), "subset_tasks": [],
    "cursor_model": "fx-model", "claude_code_model": "fx-model", "claude_code_effort": None,
    "monet_code_model": "fx-model", "monet_code_effort": None,
    "meta_model": "fx-model", "meta_effort": None,
    "analyze_timeout_s": 1, "implement_timeout_s": 1, "review_timeout_s": 1,
}

# Case-input keys that are not PipelineConfig field names.
_RESOLVER_KEYS = {
    "max_canary_failures": "resolver_mini_eval_max_canary_failures",
    "min_claimed_win_rate": "resolver_mini_eval_min_claimed_win_rate",
    "max_canary_failure_rate": "resolver_mini_eval_max_canary_failure_rate",
    "min_rate_margin": "resolver_mini_eval_min_rate_margin",
    "final_min_net_gain": "resolver_final_min_net_gain",
}


def declared_defaults(pl: Any) -> dict[str, Any]:
    """Every PipelineConfig field that declares a plain default, at that default."""
    return {f.name: f.default for f in dataclasses.fields(pl.PipelineConfig)
            if f.default is not dataclasses.MISSING}


def _cfg(inp: dict) -> SimpleNamespace:
    """cfg = PipelineConfig's declared defaults + :data:`_UNDECLARED` + the case's inputs."""
    pl = modules().pl
    fields = {f.name for f in dataclasses.fields(pl.PipelineConfig)}
    cfg: dict[str, Any] = {**declared_defaults(pl), **_UNDECLARED}
    for key, value in inp.items():
        if key in fields:
            cfg[key] = list(value) if key == "subset_tasks" else value
    for key, value in (inp.get("resolver") or {}).items():
        cfg[_RESOLVER_KEYS[key]] = value
    return SimpleNamespace(**cfg)


def _node(spec: dict | None, default_id: str) -> SimpleNamespace:
    spec = dict(spec or {})
    return SimpleNamespace(
        id=spec.get("id", default_id),
        commit_sha=spec.get("commit_sha", "0" * 40),
        score=spec.get("score", 0.5),
        improved_tasks=list(spec.get("improved_tasks", [])),
        regressed_tasks=list(spec.get("regressed_tasks", [])),
        solved_tasks=list(spec.get("solved_tasks", [])),
        failed_tasks=list(spec.get("failed_tasks", [])),
        partially_solved_tasks=list(spec.get("partially_solved_tasks", [])),
        job_log_path=spec.get("job_log_path"),
        commits=[],
    )


def _pipeline(m: SimpleNamespace, inp: dict, tmp: Path) -> Any:
    p = object.__new__(m.pl.SelfEvolvePipeline)
    p.cfg = _cfg(inp)
    p.log = _LOG
    p.pipeline_id = inp.get("pipeline_id", "fx-pid")
    p.claimed_tasks = list(inp.get("claimed_tasks", []))
    p.passing_for_canary = list(inp.get("passing_for_canary", []))
    p.parent_node = _node(inp.get("parent"), "fx-parent")
    p.child_node = _node(inp.get("child"), "fx-child")
    p.worktree = SimpleNamespace(monet_dir=Path("/fx/wt/monet"), eval_dir=Path("/fx/wt"),
                                 monet_branch="fx-branch")
    p.campaign_dir = Path("/fx/campaign")
    p.prompts_dir_path = tmp / "prompts"
    p.prompts_dir_path.mkdir(parents=True, exist_ok=True)
    p.cursor_log_dir = tmp / "cursor"
    p.cursor_log_dir.mkdir(parents=True, exist_ok=True)
    p.conn = m.tree.connect(tmp / "state.db")
    p._sticky_canary = {}
    p._prune_node = False
    p._consolidate_node = False
    p._transport_failures = 0
    p.guard_violated_ever = False
    p._search_eval = lambda node=None: None
    return p


# ── seams ────────────────────────────────────────────────────────────────────

def run_iteration(inp: dict, tmp: Path) -> dict:
    """``_run_iteration(i)`` with the §E.1 stubs; returns the gate's observable outputs."""
    m = modules()
    pl = m.pl
    rec: dict[str, Any] = {"reset_to": 0, "mini_eval_calls": 0, "mini_eval_tasks": [],
                           "gate_calls": []}
    mini = inp["mini"]
    patch = Patcher()
    try:
        with case_env(inp.get("config"), inp.get("bench_options")):
            p = _pipeline(m, inp, tmp)
            patch.set(pl.worktree, "head_sha", lambda *a, **k: "pre")
            patch.set(pl.worktree, "commits_since", lambda *a, **k: list(inp.get("new_shas", ["c1"])))
            patch.set(pl.worktree, "diff_against", lambda *a, **k: inp.get("diff_text", ""))

            def _reset(*a, **k):
                rec["reset_to"] += 1
            patch.set(pl.worktree, "reset_to", _reset)
            plan = inp.get("plan_text", "## Plan\n\n" + "step " * 80)
            patch.set(pl.meta_agent, "run", lambda *a, **k: SimpleNamespace(error=None, text=plan))
            for name in ("_render_analyze_prompt", "_render_implement_prompt",
                         "_render_review_prompt"):
                patch.set(p, name, lambda *a, **k: "fx prompt")
            for name in ("_save_prompt", "_effort_append", "_persist_iteration_outcome"):
                patch.set(p, name, lambda *a, **k: None)
            patch.set(p, "_iteration_input_logs", lambda i: Path("/fx/job-missing"))
            patch.set(p, "_read_test_outputs", lambda *a, **k: inp.get("test_outputs"))
            patch.set(p, "_archive_mini_eval_result", lambda job_dir, i: job_dir)
            patch.set(p, "_heartbeat_during_eval", lambda label: contextlib.nullcontext())

            def _screened(tasks, *, iteration):
                rec["mini_eval_calls"] += 1
                rec["mini_eval_tasks"] = list(tasks)
                return SimpleNamespace(
                    task_rewards=dict(mini["task_rewards"]),
                    task_pass_rates=dict(mini.get("task_pass_rates") or mini["task_rewards"]),
                    job_dir=Path("/fx/mini-job"), score=mini.get("score", 0.5),
                    n_trials=mini.get("n_trials", 3), n_errors=mini.get("n_errors", 0))
            patch.set(p, "_run_mini_eval_screened", _screened)
            patch.set(pl.tree, "append_commits", lambda *a, **k: None)
            patch.set(pl.tree, "get_node", lambda conn, node_id: p.child_node)

            rv_decision = inp.get("reasoned_verdict_decision")
            if rv_decision is not None:
                # Only the verdict's LLM call is replaced: the evidence path in the pipeline runs.
                def _decide(evidence, *, surface=None, **k):
                    rec["gate_calls"].append("reasoned_verdict.decide")
                    return m.rv.Verdict(
                        decision=rv_decision, confidence=0.9, rationale="fx",
                        surface=surface or "")
                patch.set(m.rv, "decide", _decide)

            # Pass-through spy (not a stub): records whether the canary-screen fallback ran.
            floor = p._mixture_floor_allows

            def _floor_spy(passed):
                rec["gate_calls"].append("_mixture_floor_allows")
                return floor(passed)
            patch.set(p, "_mixture_floor_allows", _floor_spy)

            out = p._run_iteration(inp.get("iteration", 1))
    finally:
        patch.undo()
        with contextlib.suppress(Exception):
            p.conn.close()  # type: ignore[possibly-undefined]
    return {
        "canary_tasks": list(out.canary_tasks),
        "failed_canary_tasks": list(out.failed_canary_tasks),
        "canary_passed": bool(out.canary_passed),
        "mini_eval_net_gain": out.mini_eval_net_gain,
        "guard_violations": list(out.guard_violations),
        "reverted": bool(out.reverted),
        "reason": out.reason,
        "reset_calls": rec["reset_to"],
        "mini_eval_calls": rec["mini_eval_calls"],
        "mini_eval_tasks": rec["mini_eval_tasks"],
        "gate_calls": rec["gate_calls"],
    }


def mini_eval_screened(inp: dict, tmp: Path) -> dict:
    """``_run_mini_eval_screened`` with ``_run_mini_eval`` recorded (one call per k)."""
    m = modules()
    calls: list[int | None] = []
    patch = Patcher()
    try:
        with case_env(inp.get("config")):
            p = _pipeline(m, inp, tmp)

            def _run(tasks, *, iteration, _k_override=None):
                calls.append(_k_override)
                score = inp["scores"][min(len(calls), len(inp["scores"])) - 1]
                return SimpleNamespace(score=score, job_dir=Path("/fx/mini-job"))
            patch.set(p, "_run_mini_eval", _run)
            res = p._run_mini_eval_screened(list(inp["tasks"]), iteration=inp.get("iteration", 1))
    finally:
        patch.undo()
    return {"run_mini_eval_calls": len(calls), "k_overrides": calls, "final_score": res.score}


def acquire_claims(inp: dict, tmp: Path) -> dict:
    """``_acquire_claimed_tasks`` on a seeded DB; ``pool.pick_and_claim`` is spied on, not replaced."""
    m = modules()
    seen: list[dict] = []
    real = m.pool.pick_and_claim
    patch = Patcher()
    try:
        with case_env(inp.get("config"), inp.get("bench_options")):
            p = _pipeline(m, inp, tmp)
            for n in inp["nodes"]:
                p.conn.execute(
                    "INSERT INTO nodes (id, campaign, branch_name, subset, parent_id, status, "
                    "score, failed_tasks_json, solved_tasks_json, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,'2026-01-01','2026-01-01')",
                    (n["id"], p.cfg.campaign, f"evolve/{n['id']}", p.cfg.subset_label,
                     n.get("parent_id"), "completed", n["score"],
                     json.dumps(n.get("failed", [])), json.dumps(n.get("solved", []))),
                )
            p.conn.commit()

            def _spy(*a, **k):
                seen.append({key: k[key] for key in ("k", "subset_filter", "pipeline_id")})
                return real(*a, **k)
            patch.set(m.pool, "pick_and_claim", _spy)
            claimed = p._acquire_claimed_tasks()
    finally:
        patch.undo()
        with contextlib.suppress(Exception):
            p.conn.close()  # type: ignore[possibly-undefined]
    return {"claimed": list(claimed), "pick_and_claim_calls": seen}


def resolver_final(inp: dict, tmp: Path) -> dict:
    m = modules()
    p = object.__new__(m.pl.SelfEvolvePipeline)
    p.cfg = _cfg(inp)
    ok, net = p._resolver_final_accepts(score_improved=inp["score_improved"],
                                        improved_tasks=list(inp["improved_tasks"]),
                                        regressed_tasks=list(inp["regressed_tasks"]))
    return {"accepts": bool(ok), "net_gain": net}


def improved_spec(inp: dict, tmp: Path) -> dict:
    """MAIN ``_finalize``'s ``improved`` predicate (pipeline.py:5327-5331), as a spec row.

    ``_finalize`` is not driven (git, DB, eval archiving); this records the rule it applies:
    strictly above the parent, and False when either score is missing.
    """
    ps, fs = inp["parent_score"], inp["final_score"]
    return {"improved": ps is not None and fs is not None and fs > ps}


def task_deltas(inp: dict, tmp: Path) -> dict:
    m = modules()
    improved, regressed = m.tree.task_deltas(
        parent_solved=list(inp["parent_solved"]), parent_unsolved=list(inp["parent_unsolved"]),
        child_solved=list(inp["child_solved"]), child_unsolved=list(inp["child_unsolved"]))
    return {"improved": list(improved), "regressed": list(regressed)}


def scan_diff(inp: dict, tmp: Path) -> dict:
    m = modules()
    with case_env():
        v = m.generalization.scan_diff(inp["diff_text"], claimed_tasks=list(inp["claimed_tasks"]),
                                       test_outputs=inp.get("test_outputs"))
    return {"violations": [str(x) for x in v]}


def scan_diff_locality(inp: dict, tmp: Path) -> dict:
    m = modules()
    with case_env():
        v = m.generalization.scan_diff_locality(inp["diff_text"],
                                                max_deletions=inp.get("max_deletions", 40))
    return {"violations": [str(x) for x in v]}


def anti_cheat(inp: dict, tmp: Path) -> dict:
    m = modules()
    return {"hits": list(m.anti_cheat.scan_diff_for_eval_tampering(inp["diff_text"]))}


def env_predicates(inp: dict, tmp: Path) -> dict:
    """The env-derived switches a config knob sets, read through the pipeline's own helpers."""
    m = modules()
    pl = m.pl
    with case_env(inp.get("config"), inp.get("bench_options")) as applied:
        return {
            "env": dict(sorted(applied.items())),
            "fractional_gate_on": pl._fractional_gate_on(),
            "regression_margin": pl._regression_margin(),
            "confirm_before_parent": pl._confirm_before_parent(),
            "confirm_k_samples": pl._confirm_k_samples(),
            "guard_count": pl._guard_count(default=inp.get("guard_canary_count", 3)),
        }


def prompt(inp: dict, tmp: Path) -> dict:
    """One rendered proposer prompt. Every path rendered into the text is a fixed ``/fx/`` path."""
    m = modules()
    builder = inp["builder"]
    with case_env(inp.get("config")):
        p = _pipeline(m, inp, tmp)
        try:
            i = inp.get("iteration", 1)
            if builder == "analyze":
                text = p._render_analyze_prompt(i, Path(inp.get("input_logs", "/fx/job-missing")))
            elif builder == "implement":
                text = p._render_implement_prompt(i, Path("/fx/prompts/iter_1_plan.md"),
                                                  inp.get("plan_text", "fx plan"))
            elif builder == "review":
                text = p._render_review_prompt(i, inp.get("pre_iter_sha", "f" * 40))
            else:
                raise ValueError(builder)
        finally:
            p.conn.close()
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "len": len(text), "text": text}


SEAMS: dict[str, Callable[[dict, Path], dict]] = {
    "run_iteration": run_iteration,
    "mini_eval_screened": mini_eval_screened,
    "acquire_claims": acquire_claims,
    "resolver_final": resolver_final,
    "improved_spec": improved_spec,
    "task_deltas": task_deltas,
    "scan_diff": scan_diff,
    "scan_diff_locality": scan_diff_locality,
    "anti_cheat": anti_cheat,
    "env_predicates": env_predicates,
    "prompt": prompt,
}


def run_case(case: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="golden-") as d:
        return SEAMS[case["seam"]](case["inputs"], Path(d))


def jsonable(obj: Any) -> Any:
    """Round-trip through JSON so tuples/lists and key order compare the way the files store them."""
    return json.loads(json.dumps(obj, sort_keys=True))


__all__ = ["GOLDEN_DIR", "SEAMS", "case_env", "jsonable", "modules", "run_case"]
_ = sqlite3  # the DB is sqlite via evolve.tree.connect
