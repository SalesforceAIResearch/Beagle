"""Drive DarwinX's default gate and prompt code from fixed inputs, with no repo, worktree or LLM.

Shared by the generator (``gen_main_golden.py``, run once on origin/main 73e112f) and the
replay test (``tests/unit/test_golden_default_behaviour.py``). One function per seam takes a
case's ``inputs`` dict and returns the observed outputs as plain JSON data; the generator
stores that as ``expected``, and the replay compares it field by field.

Seams:

* ``run_iteration``: the whole ``SelfEvolvePipeline._run_iteration`` (the Layer-2 scan,
  canary pick, the Layer-3 canary verdict and accept/revert). The stubs are exactly
  origin/main's own set (see ``_STUBBED`` below): proposer stages, git, DB writes, eval
  archiving and the mini-eval job itself. The verdict code runs unstubbed.
  It also spies on ``_mixture_floor_allows`` (pass-through, :data:`_SPIED_RUN_ITERATION`) and,
  in reasoned-verdict cases, replaces the verdict's LLM call (:data:`_STUBBED_REASONED_VERDICT`).
  The ``meta_agent.run`` stub records every proposer call (stage, workspace, model, effort,
  timeout, prompt length, ...) under ``meta_agent_calls``, so the replay also pins the default
  proposer call path.
* ``mini_eval_screened``: ``_run_mini_eval_screened`` with ``_run_mini_eval`` recorded, for the
  escalation knob (``gate_escalate_k``); :data:`_STUBBED_MINI_EVAL_SCREENED`.
* ``acquire_claims``: ``_acquire_claimed_tasks`` on a seeded sqlite DB, with
  ``pool.pick_and_claim`` spied on (pass-through, :data:`_SPIED_ACQUIRE_CLAIMS`), for
  ``priority_tasks``.

Every driven seam ends with ``Patcher.check``: anything patched outside the seam's tables fails
the case.
* pure parts: ``resolver_final``, ``improved_spec``, ``task_deltas``, ``scan_diff``,
  ``scan_diff_locality``, ``anti_cheat``, ``env_predicates``.
* ``prompt``: ``_render_analyze_prompt`` / ``_render_implement_prompt`` /
  ``_render_review_prompt`` with fixed fake ``/fx/`` paths.
* ``finalize``: ``SelfEvolvePipeline._finalize`` (the keep decision after the final eval). Its
  own stub set is :data:`_STUBBED_FINALIZE`: git, DB writes, eval archiving and the final eval
  job itself (``_run_full`` / ``eval_runner.run_full_avg_k`` / ``eval_runner.run_subset``).
  The claimed-win propagation, the deltas, the ``improved`` rule and the node-status branches
  run unstubbed; this pipeline's mini-eval claimed rewards are real rows in a sqlite DB.

``cfg`` is a SimpleNamespace built from PipelineConfig's *declared* defaults (fields with a plain
default, and bare ``list``/``dict`` factories at their empty value; other factories and required
fields get fixed fake values) overlaid with the case's inputs. So a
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
import sys
import tempfile
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "tests" / "fixtures" / "golden_main"

# The run_iteration stub table, by name. The replay must not stub anything else.
_STUBBED = (
    "worktree.head_sha", "worktree.commits_since", "worktree.diff_against", "worktree.reset_to",
    "meta_agent.run",
    "_render_analyze_prompt", "_render_implement_prompt", "_render_review_prompt",
    "_save_prompt", "_effort_append", "_persist_iteration_outcome", "_iteration_input_logs",
    "_read_test_outputs", "_archive_mini_eval_result", "_heartbeat_during_eval",
    "_run_mini_eval_screened", "tree.append_commits", "tree.get_node",
)

# The ``finalize`` seam's stub table (git, DB writes, eval archiving, the final eval job).
_STUBBED_FINALIZE = (
    "tree.update_pipeline", "tree.heartbeat", "tree.update_node", "tree.copy_latest_node_eval",
    "tree.upsert_node_eval", "tree.get_node", "worktree.head_sha", "worktree.reset_to",
    "_run_full", "eval_runner.run_full_avg_k", "eval_runner.run_subset",
    "_archive_final_eval_job_if_small", "_heartbeat_during_eval", "_push_child_branch",
    "_mark_done", "_record_experiences_from_eval", "_auto_report",
)

# What the other seams patch, beyond (or instead of) the tables above. Every seam checks at its
# end that it patched nothing outside its own allowance (``Patcher.check``).
# run_iteration: a pass-through spy (the real method runs; the call is only recorded).
_SPIED_RUN_ITERATION = ("_mixture_floor_allows",)
# run_iteration, reasoned-verdict cases only: the verdict's LLM call (the evidence path runs).
_STUBBED_REASONED_VERDICT = ("reasoned_verdict.decide",)
# mini_eval_screened: the mini-eval job itself, recorded once per k.
_STUBBED_MINI_EVAL_SCREENED = ("_run_mini_eval",)
# acquire_claims: a pass-through spy on the claim picker (the real picker runs on the seeded DB).
_SPIED_ACQUIRE_CLAIMS = ("pool.pick_and_claim",)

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


def _module_label(mod: types.ModuleType) -> str:
    """A module's name as the pipeline refers to it (``eval_runner`` for ``codingbench_eval``,
    imported ``as eval_runner``), else its last dotted component."""
    pl = sys.modules.get("evolve.pipeline")
    for alias, value in vars(pl or types.SimpleNamespace()).items():
        if value is mod:
            return alias
    return mod.__name__.rsplit(".", 1)[-1]


class Patcher:
    """setattr with undo; the generator is not a pytest test, so no monkeypatch.

    ``names`` records every patched name in the stub tables' spelling: ``"<module>.<attr>"`` for
    a module attribute, the module named as the pipeline imports it (``worktree.head_sha``,
    ``eval_runner.run_subset``), and the bare ``"<method>"`` for a pipeline attribute.
    """

    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any]] = []
        self.names: list[str] = []

    def set(self, obj: Any, name: str, value: Any) -> None:
        self._undo.append((obj, name, getattr(obj, name)))
        if isinstance(obj, types.ModuleType):
            self.names.append(f"{_module_label(obj)}.{name}")
        else:
            self.names.append(name)
        setattr(obj, name, value)

    def check(self, seam: str, *allowed: tuple[str, ...]) -> None:
        """Fail when this seam patched a name outside its allowance (the tables above)."""
        extra = sorted(set(self.names) - {n for table in allowed for n in table})
        assert not extra, f"golden seam {seam} patched names outside its stub table: {extra}"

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
    "meta_model": "fx-model", "meta_effort": "fx-effort",
    "analyze_timeout_s": 11, "implement_timeout_s": 12, "review_timeout_s": 13,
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
    """Every PipelineConfig field that declares a plain default, at that default, plus every
    field declared with a bare ``list`` / ``dict`` factory (e.g. guard_canary_tasks), empty."""
    out = {f.name: f.default_factory() for f in dataclasses.fields(pl.PipelineConfig)
           if f.default_factory in (list, dict)}
    out.update({f.name: f.default for f in dataclasses.fields(pl.PipelineConfig)
                if f.default is not dataclasses.MISSING})
    return out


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


# Keywords a MAIN proposer call site passes to ``meta_agent.run`` (pipeline.py analyze /
# implement / review); any other keyword shows up by name in the record.
_META_AGENT_KWARGS = ("prompt", "workspace", "log_path", "model", "plan_mode", "timeout_s",
                      "reasoning_effort", "command_prefix")


def _rel(path: Any, tmp: Path) -> Any:
    """A path as the case sees it: ``<tmp>/...`` under the case's temp dir, else verbatim."""
    if path is None:
        return None
    path = Path(path)
    try:
        return "<tmp>/" + path.relative_to(tmp).as_posix()
    except ValueError:
        return str(path)


def _meta_agent_call(args: tuple, kw: dict, tmp: Path) -> dict:
    """One ``meta_agent.run`` call as plain data: what the call site actually passed.

    ``stage`` comes from the log file name (``iter_<i>_<stage>.log``, ``select.log``,
    ``learnings.log``) since MAIN passes no stage argument. ``effort`` is the
    ``reasoning_effort`` keyword; ``command_prefix`` and any unknown keyword appear only when
    passed, so a call site that grows an argument shows up in the replay diff.
    """
    prompt = args[0] if args else kw.get("prompt")
    log_path = kw.get("log_path")
    stem = Path(log_path).stem if log_path is not None else ""
    parts = stem.split("_", 2)
    stage = parts[2] if len(parts) == 3 and parts[0] == "iter" else stem
    call: dict[str, Any] = {
        "stage": stage,
        "workspace": _rel(kw.get("workspace"), tmp),
        "log_path": _rel(log_path, tmp),
        "model": kw.get("model"),
        "plan_mode": kw.get("plan_mode"),
        "effort": kw.get("reasoning_effort"),
        "timeout": kw.get("timeout_s"),
        "prompt_len": len(prompt) if isinstance(prompt, str) else None,
    }
    if len(args) > 1:
        call["extra_positional"] = len(args) - 1
    if "command_prefix" in kw:
        call["command_prefix"] = jsonable(kw["command_prefix"])
    extra = sorted(set(kw) - set(_META_AGENT_KWARGS))
    if extra:
        call["other_kwargs"] = extra
    return call


# ── seams ────────────────────────────────────────────────────────────────────

def run_iteration(inp: dict, tmp: Path) -> dict:
    """``_run_iteration(i)`` with the ``_STUBBED`` stubs; returns the gate's observable outputs."""
    m = modules()
    pl = m.pl
    rec: dict[str, Any] = {"reset_to": 0, "mini_eval_calls": 0, "mini_eval_tasks": [],
                           "gate_calls": [], "meta_agent_calls": []}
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

            def _meta_run(*a, **k):
                rec["meta_agent_calls"].append(_meta_agent_call(a, k, tmp))
                return SimpleNamespace(error=None, text=plan)
            patch.set(pl.meta_agent, "run", _meta_run)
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
    patch.check("run_iteration", _STUBBED, _SPIED_RUN_ITERATION,
                _STUBBED_REASONED_VERDICT if inp.get("reasoned_verdict_decision") is not None else ())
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
        "meta_agent_calls": rec["meta_agent_calls"],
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
    patch.check("mini_eval_screened", _STUBBED_MINI_EVAL_SCREENED)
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
    patch.check("acquire_claims", _SPIED_ACQUIRE_CLAIMS)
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


def _final_result(pl: Any, rewards: dict[str, float], job_dir: Path, subset: str) -> Any:
    """The final eval's EvalResult, built by the eval runner's own row parser (one row per task)."""
    rows = [{"task_id": t, "reward": r, "resolved": r >= 1.0} for t, r in rewards.items()]
    raw = {"per_task_results": rows, "errors": [],
           "totals": {"num_tasks": len(rows), "num_tasks_resolved": sum(r >= 1.0 for r in rewards.values()),
                      "num_tasks_errored": 0}}
    job_dir.mkdir(parents=True, exist_ok=True)
    return pl.eval_runner._build_eval_result(raw, job_dir, subset=subset, task_names=list(rewards))


def _jsonable_kwargs(kw: dict, keys: tuple[str, ...]) -> dict:
    out = {}
    for key in keys:
        if key in kw:
            value = kw[key]
            out[key] = sorted(value) if isinstance(value, (set, frozenset)) else value
    return out


_UPDATE_NODE_KEYS = ("status", "score", "commit_sha", "solved_tasks_json", "failed_tasks_json",
                     "improved_tasks_json", "regressed_tasks_json")


def finalize(inp: dict, tmp: Path) -> dict:
    """``_finalize()`` with :data:`_STUBBED_FINALIZE`; returns the keep decision and what it stores.

    Inputs: ``parent`` (node spec), ``parent_eval`` (``task_rewards`` + ``score``), ``final``
    (the final eval's per-task rewards), ``mini_claimed_rewards`` (one dict per iteration, stored
    as this pipeline's ``iteration_outcomes.claimed_rewards_json``), ``claimed_tasks``,
    ``subset_tasks`` and the usual ``config``.
    """
    m = modules()
    pl = m.pl
    rec: dict[str, Any] = {"eval_calls": [], "update_node": [], "node_eval": None,
                           "reset_calls": 0, "status": None, "copy_latest_node_eval": 0}
    patch = Patcher()
    try:
        with case_env(inp.get("config"), inp.get("bench_options")):
            p = _pipeline(m, inp, tmp)
            p.iterations = []
            for n, rewards in enumerate(inp.get("mini_claimed_rewards", []), start=1):
                p.conn.execute(
                    "INSERT INTO iteration_outcomes (id, campaign, pipeline_id, node_id, iteration, "
                    "claimed_rewards_json, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,'2026-01-01','2026-01-01')",
                    (f"io-{n}", p.cfg.campaign, p.pipeline_id, p.child_node.id, n, json.dumps(rewards)))
            p.conn.commit()
            pspec = dict(inp.get("parent") or {})
            p.parent_node.subset = pspec.get("subset", "full")
            p.parent_node.unsolved_tasks = list(pspec.get("failed_tasks", []))
            p.parent_node.parent_id = None
            p.child_node.commits = list(inp.get("child_commits", ["c" * 40]))
            p.child_node.picked_commit_sha = None
            pe = inp["parent_eval"]
            prew = dict(pe["task_rewards"])
            parent_eval = SimpleNamespace(
                task_rewards=prew, score=pe["score"],
                solved_tasks=[t for t, r in prew.items() if r >= 1.0],
                failed_tasks=[t for t, r in prew.items() if r < 1.0],
                unsolved_tasks=[t for t, r in prew.items() if r < 1.0],
                partially_solved_tasks=[], improved_tasks=[], regressed_tasks=[],
                job_log_path=None, subset_label="full", metadata_json="{}")
            p._search_eval = lambda node=None: parent_eval
            final = _final_result(pl, dict(inp["final"]), tmp / "final-job", "full")

            def _eval(fn):
                def run(*a, **kw):
                    rec["eval_calls"].append({"fn": fn, "task_names": list(kw.get("task_names") or []),
                                              "k_samples": kw.get("k_samples")})
                    return final
                return run
            patch.set(p, "_run_full", _eval("_run_full"))
            patch.set(pl.eval_runner, "run_full_avg_k", _eval("run_full_avg_k"))
            patch.set(pl.eval_runner, "run_subset", _eval("run_subset"))
            for name in ("update_pipeline", "heartbeat"):
                patch.set(pl.tree, name, lambda *a, **k: None)
            patch.set(pl.tree, "update_node",
                      lambda conn, nid, **kw: rec["update_node"].append(
                          _jsonable_kwargs(kw, _UPDATE_NODE_KEYS)))

            def _copy(*a, **k):
                rec["copy_latest_node_eval"] += 1
            patch.set(pl.tree, "copy_latest_node_eval", _copy)

            def _upsert(conn, **kw):
                rec["node_eval"] = _jsonable_kwargs(
                    kw, ("score", "solved_tasks", "improved_tasks", "regressed_tasks", "task_rewards"))
                return SimpleNamespace(id="fx-eval", score=kw["score"])
            patch.set(pl.tree, "upsert_node_eval", _upsert)
            patch.set(pl.tree, "get_node", lambda conn, node_id: p.child_node)
            patch.set(pl.worktree, "head_sha", lambda *a, **k: "c" * 40)

            def _reset(*a, **k):
                rec["reset_calls"] += 1
            patch.set(pl.worktree, "reset_to", _reset)
            patch.set(p, "_archive_final_eval_job_if_small", lambda job_dir: job_dir)
            patch.set(p, "_heartbeat_during_eval", lambda label: contextlib.nullcontext())
            for name in ("_push_child_branch", "_record_experiences_from_eval", "_auto_report"):
                patch.set(p, name, lambda *a, **k: None)

            def _done(status):
                rec["status"] = status
            patch.set(p, "_mark_done", _done)
            rc = p._finalize()
    finally:
        patch.undo()
        with contextlib.suppress(Exception):
            p.conn.close()  # type: ignore[possibly-undefined]
    patch.check("finalize", _STUBBED_FINALIZE)
    return {
        "return": rc,
        "status": rec["status"],
        "eval_calls": rec["eval_calls"],
        "update_node": rec["update_node"],
        "node_eval": rec["node_eval"],
        "reset_calls": rec["reset_calls"],
        "copy_latest_node_eval": rec["copy_latest_node_eval"],
        "final_task_rewards": dict(final.task_rewards),
        "final_solved": sorted(final.solved_tasks),
    }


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
    "finalize": finalize,
}


def run_case(case: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="golden-") as d:
        return SEAMS[case["seam"]](case["inputs"], Path(d))


def jsonable(obj: Any) -> Any:
    """Round-trip through JSON so tuples/lists and key order compare the way the files store them."""
    return json.loads(json.dumps(obj, sort_keys=True))


__all__ = ["GOLDEN_DIR", "SEAMS", "case_env", "jsonable", "modules", "run_case"]
_ = sqlite3  # the DB is sqlite via evolve.tree.connect
