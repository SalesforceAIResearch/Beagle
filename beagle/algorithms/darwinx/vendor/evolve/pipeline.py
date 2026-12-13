"""Self-evolve pipeline orchestrator.

Implements the three-phase loop described in the plan:

  Phase 1 — Preparation:    open DB, select parent, create worktree + monet_code branch.
  Phase 2 — Optional baseline: parse provided baseline logs OR run baseline eval.
  Phase 3 — Self-evolve loop: claim ≤2 failing tasks, then for each iteration:
      analyze (cursor-agent --plan) → implement (cursor-agent) → review/test/commit
      → diff scan (Layer 2 guard) → mini-eval w/ canary task (Layer 3 guard).
  After loop: full eval, optional PR + learnings.md, claim release.

Heartbeats are emitted at every stage so `self_evolve_cleanup.py` can detect
dead pipelines.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import (
    adaptive_subset,
    gate_hook,
    cursor_agent,
    generalization,
    meta_agent,
    parent_selection,
    pool,
    regression_selection,
    run_config,
    tree,
    worktree,
)

# Proposer (meta-agent) dispatch lives in ``meta_agent``: analyze/implement/review/
# select/learnings call ``meta_agent.run`` and the active backend (cursor | monet_code |
# claude_code) is selected via the ``META_AGENT`` env var. Default ``cursor`` forwards
# verbatim to cursor_agent, so behaviour is byte-identical to the pre-dispatch pipeline.
# All backends return a ``cursor_agent.CursorResult`` and share the agent-agnostic
# ``cursor_agent.render_prompt`` / DEFAULT_TIMEOUT_S / CursorResult.

# Eval seam: route every run_full / run_subset (mini-eval) / final-eval and
# result-parse call through the coding-bench adapter instead of the pristine
# exp_05 ``eval_runner`` (which shelled out to monet_code_eval's
# ``scripts/run_harbor.sh``). ``codingbench_eval`` re-exports the SAME public
# surface — run_full / run_subset / parse_existing_result_dir /
# restrict_to_subset / task_base / task_bases / EvalResult /
# EvalInfrastructureError — so the pipeline contract is unchanged; only the
# backend that PRODUCES the EvalResult differs (``python -m runner.run``
# against terminal-bench-v2 + monet + local). See codingbench_eval.py and
# docs/self_evolve/PHASE1_NOTES.md for the mapping.
from . import codingbench_eval as eval_runner

def _prompt_path(name: str, overlay: str | None = None) -> Path:
    """Prompt template lookup with optional overlay directories.

    ``overlay`` is the run's ``prompt_dir`` field (R67). A template it holds wins; any other
    falls through to the lookup below, which is unchanged when ``overlay`` is None.

    DARWINX_GATE_PROMPT_DIR may hold variants for a non-monet agent; only the files
    that actually differ need to exist there, everything else falls through to
    the defaults. Keeps one prompt set authoritative instead of forking all 16.

    It accepts a ``os.pathsep``-separated *list*, searched left to right, so a
    variant can layer on another variant instead of copying it. That matters
    because the surfaces differ per benchmark: mini's prompt surface is
    ``config/benchmarks/swebench.yaml`` on SWE-V but ``config/mini.yaml`` on
    TB2.1 (Harbor runs the console script, which reads the latter). Without
    layering, a TB2.1 mini prompt set would have to duplicate every mini file to
    correct two of them, and the copies would drift.
    """
    if overlay:
        candidate = Path(overlay).expanduser() / name
        if candidate.is_file():
            return candidate
    override = os.environ.get("DARWINX_GATE_PROMPT_DIR", "").strip()
    for part in override.split(os.pathsep):
        part = part.strip()
        if not part:
            continue
        candidate = Path(part).expanduser() / name
        if candidate.is_file():
            return candidate
    return Path(__file__).resolve().parent / "prompts" / name




DEFAULT_FINAL_EVAL_ARCHIVE_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_REVIEW_TIMEOUT_S = 15 * 60
DEFAULT_EVAL_HEARTBEAT_INTERVAL_S = 60.0

# Cap on how large the regression-resolver's sticky canary can grow within
# one pipeline run. Any iteration that breaks a parent-solved task adds it
# to the sticky set; without a cap a noisy task could permanently inflate
# every subsequent iteration's mini-eval cost. When the cap is hit, the
# oldest-broken entry is evicted (FIFO by `iteration first observed`).
STICKY_CANARY_MAX = 50

# Auto canary count for `regression_resolve` pipelines on full-suite runs
# when `resolver_preservation_canary_count` is left at 0 (the default).
# Picks ~min(this, len(parent_solved)/3) fragility-ranked tasks per iteration
# so a regression on any of them is caught before the iteration's commits
# get kept and propagated to phase 4.
RESOLVER_AUTO_CANARY_FULL_SUITE = 20


def _final_eval_archive_max_bytes() -> int:
    raw = os.environ.get("DARWINX_EVAL_FINAL_ARCHIVE_MAX_BYTES")
    if raw is None:
        return DEFAULT_FINAL_EVAL_ARCHIVE_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_FINAL_EVAL_ARCHIVE_MAX_BYTES


def _infra_eval_retries() -> int:
    """How many times to retry a full eval that died with a WHOLE-JOB infra
    failure before giving up (and marking the node failed). Default 6; set
    DARWINX_EVAL_INFRA_RETRIES=0 to restore the old fail-on-first-infra-error
    behaviour. Per-task infra failures are already tolerated inside the eval
    runner, so this only fires on a global cluster/tunnel/gateway outage.

    Raised from 2 -> 6 for overnight autonomy: shared upstream gateway outages
    can last tens of minutes (observed a ~53-min window). With the backoff below
    (capped at 120s) 6 retries ride out ~10 min uncontended; overnight drivers
    export a much larger value (e.g. 40 -> ~80 min) so a single backend restart
    doesn't fail a node whose evolve work already completed."""
    raw = os.environ.get("DARWINX_EVAL_INFRA_RETRIES", "6").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 6


def _dir_size_bytes(path: Path, *, max_bytes: int | None = None) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
            if max_bytes is not None and total > max_bytes:
                return total
    return total


def _eval_heartbeat_interval_s() -> float:
    raw = os.environ.get("DARWINX_EVAL_EVAL_HEARTBEAT_INTERVAL_S")
    if raw is None:
        return DEFAULT_EVAL_HEARTBEAT_INTERVAL_S
    try:
        return max(1.0, float(raw))
    except ValueError:
        return DEFAULT_EVAL_HEARTBEAT_INTERVAL_S


def _progress_signal_on() -> bool:
    """MOSS-style graded progress signal (DARWINX_GATE_PROGRESS_SIGNAL=1).

    When on, the picker and the per-iteration effort summary surface the raw
    k-sample pass-rate per claimed task so partial progress on a not-yet-flipped
    task is visible and rewarded instead of binarized away. Default OFF keeps the
    control arm byte-identical.
    """
    return os.environ.get("DARWINX_GATE_PROGRESS_SIGNAL", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _diff_paths(diff_text: str) -> list[str]:
    """Every path a unified diff names (``+++ b/`` and ``--- a/`` lines)."""
    paths: list[str] = []
    for raw in diff_text.splitlines():
        if raw.startswith(("+++ b/", "--- a/")):
            path = raw[6:]
            if path and path != "/dev/null":
                paths.append(path)
    return paths


def _additive_scope_on() -> bool:
    """Additive-scope constraint (DARWINX_GATE_ADDITIVE_SCOPE=1).

    When on, the Layer-2 guard also rejects non-additive (destructive) diffs that
    rewrite monet's shared core — the v5-campaign failure mode where fixing a
    claimed task regressed 13-24 build/git/systems tasks. Reverting + re-prompting
    steers the proposer toward additive, isolated changes. Default off = control.
    """
    return os.environ.get("DARWINX_GATE_ADDITIVE_SCOPE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _additive_max_deletions() -> int:
    """Deletion budget for the additive-scope guard (default 40)."""
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_MAX_DELETIONS", "40")))
    except ValueError:
        return 40


def _prune_enabled() -> bool:
    """Subtraction as a first-class variant (DARWINX_GATE_PRUNE_ENABLED=1).

    Every other variant kind only ADDS: the proposer prompt forbids deletion, the
    additive-scope guard bounds it, and the preserve-extend contract names
    earlier-added skills as invariants. An evolved agent therefore accumulates
    modifications monotonically -- across all prior campaigns not one skill file
    was ever deleted -- so dead cues, redundant procedures, and locally-helpful
    but globally-harmful guards pile up with no way out.

    When on, a fraction of nodes (``DARWINX_GATE_PRUNE_RATE``) are PRUNE nodes: they
    get the subtraction prompt, are exempt from the deletion guards, and can be
    accepted for preserving behavior while shrinking the agent. Default off, so a
    control arm is byte-identical to the additive-only pipeline.
    """
    return os.environ.get("DARWINX_GATE_PRUNE_ENABLED", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _prune_rate() -> float:
    """Fraction of eligible nodes drawn as PRUNE nodes (default 0.2).

    Kept well below 0.5: subtraction is a maintenance operation on what the
    additive nodes produced, so it only has material to work on if additive
    nodes remain the majority.
    """
    try:
        return min(1.0, max(0.0, float(os.environ.get("DARWINX_GATE_PRUNE_RATE", "0.2"))))
    except ValueError:
        return 0.2


def _prune_min_lineage() -> int:
    """Accumulated lineage commits required before a node may be a PRUNE (default 3).

    A prune node needs something to remove. Near the root -- which for a clean
    base-rooted campaign is a pristine agent -- there are no accumulated
    modifications, so drawing a prune there wastes the node.
    """
    try:
        return max(1, int(os.environ.get("DARWINX_GATE_PRUNE_MIN_LINEAGE", "3")))
    except ValueError:
        return 3


def _guard_autoexclude_on() -> bool:
    """Automatically retire guard tasks that veto many unrelated candidates
    (DARWINX_GATE_GUARD_AUTOEXCLUDE=1). Default off: silently dropping a guard is a
    real loss of regression coverage, so it must be asked for."""
    return os.environ.get("DARWINX_GATE_GUARD_AUTOEXCLUDE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _guard_autoexclude_threshold() -> int:
    """Distinct pipelines a task must veto before it is retired (default 4).

    Four unrelated diffs failing the same task is weak evidence against all four
    and strong evidence against the task. Set high enough that a genuinely
    fragile area of the agent is not de-guarded after one bad run.
    """
    try:
        return max(2, int(os.environ.get("DARWINX_GATE_GUARD_AUTOEXCLUDE_THRESHOLD", "4")))
    except ValueError:
        return 4


def _consolidate_enabled() -> bool:
    """Rewrite-for-simplicity as a first-class variant (DARWINX_GATE_CONSOLIDATE_ENABLED=1).

    PRUNE can only DELETE, and only what this campaign's lineage added -- its
    prompt names stock product functionality as off-limits and its verdict rule
    demands a deletion-dominated diff. That covers dead weight but not the move
    that actually makes a harness better: rewriting several accumulated special
    cases into one general mechanism, or replacing a pre-evolve component the
    agent has outgrown. Such a rewrite is often line-neutral, so every existing
    variant rejects it -- additive nodes because it deletes, prune nodes because
    it adds.

    A CONSOLIDATE node is exempt from the additive and extension contracts, may
    edit base/pre-evolve code, and is accepted for holding capability while
    measurably lowering harness complexity. Default off so an additive-only
    control arm stays byte-identical.
    """
    return os.environ.get("DARWINX_GATE_CONSOLIDATE_ENABLED", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _consolidate_rate(depth: int) -> float:
    """Fraction of eligible nodes drawn as CONSOLIDATE, rising with lineage depth.

    The target trajectory is grow-THEN-simplify: early on there is little
    accumulated structure worth folding together, and spending nodes on rewriting
    a pristine base buys nothing. Later, the accumulated special cases are exactly
    what is holding the score down. A flat rate would interleave the two phases
    and blur the trend we are trying to demonstrate, so the rate ramps instead.
    """
    try:
        base = min(1.0, max(0.0, float(os.environ.get("DARWINX_GATE_CONSOLIDATE_RATE", "0.3"))))
    except ValueError:
        base = 0.3
    try:
        late = min(1.0, max(0.0, float(os.environ.get("DARWINX_GATE_CONSOLIDATE_RATE_LATE", "0.5"))))
    except ValueError:
        late = 0.5
    try:
        late_depth = max(1, int(os.environ.get("DARWINX_GATE_CONSOLIDATE_LATE_DEPTH", "5")))
    except ValueError:
        late_depth = 5
    return late if depth >= late_depth else base


def _consolidate_min_lineage() -> int:
    """Lineage depth before CONSOLIDATE may be drawn (default 2).

    Lower than PRUNE's 3: a consolidation does not need accumulated material to
    delete, because it may also rewrite pre-evolve code. But at depth 0-1 the
    agent is still essentially the stock harness and the growth phase has barely
    started, so drawing one there is premature.
    """
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_CONSOLIDATE_MIN_LINEAGE", "2")))
    except ValueError:
        return 2


# Error text that means "we never reached the model", as opposed to "the model
# answered and the answer was poor". Node's fetch says `fetch failed`; the
# sanitizer path says 502/UpstreamUnreachable; a dead socket says connection
# refused. Retrying any of these costs an iteration and cannot succeed until a
# human restores the transport.
_TRANSPORT_ERROR_MARKERS = (
    "fetch failed",
    "econnrefused",
    "connection refused",
    "upstreamunreachable",
    "502",
    "503",
    "bad gateway",
    "service unavailable",
    "name or service not known",
    "temporary failure in name resolution",
    "network is unreachable",
    "no route to host",
)


def _is_proposer_transport_failure(result) -> bool:
    """Could we not REACH the proposer's model? (vs. it answering badly.)

    Deliberately narrow. A timeout is NOT included: a stage that ran for its
    whole cap may have been doing real work on a starved host, and aborting a
    campaign for that would throw away a slow-but-working run.
    """
    err = str(getattr(result, "error", "") or "").lower()
    if not err:
        return False
    if any(m in err for m in _TRANSPORT_ERROR_MARKERS):
        return True
    # An exit code with no output at all and no recognisable message: the CLI
    # died before it could say anything.
    return bool(err) and not (getattr(result, "text", "") or "").strip()


def _transport_abort_after() -> int:
    """Consecutive proposer transport failures before the loop gives up (default 2).

    Two rather than one: a single blip is exactly what the gateway's own retry
    window exists to absorb, and aborting on it would make a campaign fragile to
    a momentary reconnect. Two in a row is a dead transport. 0 disables the abort
    and restores the previous behaviour of spending every iteration.
    """
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_TRANSPORT_ABORT_AFTER", "2")))
    except ValueError:
        return 2


def _consolidate_force_k() -> int:
    """Accepted additive nodes on a lineage before the next node MUST compact.

    WHY A TRIGGER AND NOT A RATE. The lottery cannot deliver grow-then-
    consolidate on this search. It is gated on lineage depth, and depth only
    grows if something extends the same line; when improvements are rare, parent
    selection keeps returning the same good node, the tree grows wide, and the
    depth condition is never met. A 60-node campaign can therefore be 60
    additive leaves and zero consolidations -- observed, with the health line
    reporting the threshold as "NOT YET REACHABLE" for an entire run.

    So compaction is scheduled instead of drawn: after K accepted additive nodes
    on a lineage, the next node on it is a CONSOLIDATE. 0 disables the trigger
    and restores pure-lottery behaviour.
    """
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_CONSOLIDATE_FORCE_K", "0")))
    except ValueError:
        return 0


def _consolidate_on_bloat() -> bool:
    """Also force a compaction when the harness grew and fitness did not.

    The second half of the same argument: accretion is only visible as a trend,
    and by the time it shows up in the score it has already cost several
    generations. Size up with fitness flat is the earliest honest signal.
    """
    return os.environ.get("DARWINX_GATE_CONSOLIDATE_ON_BLOAT", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _hybrid_archive_on() -> bool:
    """Hybrid quality-diversity archive (DARWINX_GATE_HYBRID_ARCHIVE=1).

    When on, an improved-but-regressed candidate (gate verdict MODIFIED, not a
    cheat, regressions bounded) is NOT reset-to-parent. It proceeds to the full
    eval and is persisted as a distinct SCORED node with its improved/regressed
    deltas — a stepping stone the (already-enabled) regression-resolver, node
    merger, and broaden parent-selection can build on. This converts the search
    from greedy hill-climbing (which discards stepping stones and gets stuck at a
    coupled local optimum) into a memetic/quality-diversity search, while
    promotion of the shippable best stays strict (clean no-regression full eval)
    and anti-cheat stays a hard reject. Default off = greedy control arm.
    """
    return os.environ.get("DARWINX_GATE_HYBRID_ARCHIVE", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _defer_node_full_eval() -> bool:
    """Defer the per-node FULL eval (DARWINX_GATE_DEFER_NODE_FULL_EVAL=1).

    Minibatch-SGD intent: a clean-improving node should be allowed to EXTEND
    (keep taking cheap gradient steps), not pay an expensive 89-task full eval the
    moment it improves. When on, ``_finalize`` scores the node on the cheap
    claimed+rotating-guard set (mini-eval shape) — enough to rank it for parent
    selection (which already prefers the search/mini-eval score) and let it be a
    parent — and the only place the full avg@k runs is the end-of-campaign
    top-N confirm. Default off = legacy per-node full eval.
    """
    return os.environ.get("DARWINX_GATE_DEFER_NODE_FULL_EVAL", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _fixed_eval_panel() -> bool:
    """Score every node of a campaign on ONE shared panel (DARWINX_GATE_FIXED_EVAL_PANEL=1).

    Without this, ``_defer_node_full_eval`` scores each node on its own
    ``claimed + guards`` set, so the denominator is chosen by the node. Since the
    numerator (tasks the harness can actually solve) barely moves between nodes,
    claiming fewer tasks raises the score arithmetically, and parent selection
    ranks on exactly that score. Campaign ``mini_dev_0801`` is the worked example:
    every one of its 11 scored nodes solved the same two tasks, and the only score
    change in 14 hours was the panel shrinking 12 -> 6 (0.167 -> 0.333), which the
    search read as an improvement and inherited down the whole lineage.

    A shared panel keeps the cheap-minibatch cost model but makes scores
    comparable, which is the precondition for a learning curve meaning anything.
    """
    return os.environ.get("DARWINX_GATE_FIXED_EVAL_PANEL", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _eval_panel_size() -> int:
    """Size of the shared panel. 0 (default) = use the whole campaign subset."""
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_EVAL_PANEL_SIZE", "0")))
    except ValueError:
        return 0


def _panel_digest(tasks: list[str]) -> str:
    """Stable id for a panel, so mixed-panel campaigns are detectable after the
    fact instead of silently comparing 2/6 against 2/12."""
    import hashlib
    joined = "\n".join(sorted(tasks))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


def _build_fixed_panel(subset_tasks: list[str], campaign: str) -> list[str]:
    """Deterministic shared panel: the campaign subset, optionally subsampled to
    ``DARWINX_GATE_EVAL_PANEL_SIZE``. Seeded by campaign name so a resumed campaign
    rebuilds the identical panel rather than silently switching denominators."""
    tasks = list(dict.fromkeys(subset_tasks))
    size = _eval_panel_size()
    if size <= 0 or size >= len(tasks):
        return tasks
    import random as _random
    rng = _random.Random(f"{campaign}:panel:{size}")
    return sorted(rng.sample(tasks, size))


def _archive_max_regressions() -> int:
    """Max gate-probe regressions a stepping stone may have and still be
    archived (vs hard-rejected). Bounds the explore eval budget. Default 25."""
    try:
        return max(0, int(os.environ.get("DARWINX_GATE_ARCHIVE_MAX_REGRESSIONS", "25")))
    except ValueError:
        return 25


def _bestof2_contrast_on() -> bool:
    """Best-of-2 contrastive self-analysis (DARWINX_GATE_BESTOF2_CONTRAST=1).

    For claimed tasks the agent solves SOMETIMES (some trials passed, some
    failed — the best-of-k>>avg headroom), surface the passing vs failing trial
    trajectories to the proposer and direct it to contrast them: find the
    decisive behavioural difference and encode it as a reliable rule/skill so
    the modal rollout matches the best rollout. Turns the agent's own variance
    into a self-bootstrapping learning signal. Default off = control arm.
    """
    return os.environ.get("DARWINX_GATE_BESTOF2_CONTRAST", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def _pass_rate_is_one_or_two_thirds(rate: float) -> bool:
    """True when a k-sample pass rate is exactly 1/3 or 2/3."""
    try:
        r = float(rate)
    except (TypeError, ValueError):
        return False
    return abs(r - (1.0 / 3.0)) < 1e-6 or abs(r - (2.0 / 3.0)) < 1e-6


def _fractional_gate_on() -> bool:
    """Score the gate on FRACTIONAL avg@k pass-rates instead of a binary
    majority vote (DARWINX_GATE_FRACTIONAL_GATE=1). The binary ``rate>=0.5 -> 1.0``
    collapse hides partial regressions (5/5 -> 3/5) and over-credits flaky wins
    (1/2 booked as solved), so the gate signal stops tracking the real avg@5
    objective. Default off = legacy binary majority."""
    return _env_on("DARWINX_GATE_FRACTIONAL_GATE")


def _regression_margin() -> float:
    """FALLBACK-ONLY noise floor (NOT the primary decision). The GATE (reasoned
    verdict) decides regressions from the fractional before/after rates + sample
    counts + trajectories + collective knowledge — the number is context, not a
    cutoff. This margin is only consulted on the legacy ``canary_passed`` path
    used when the LLM verdict is unavailable, to avoid flagging pure sampling
    jitter. Default 0.20."""
    return _env_float("DARWINX_GATE_REGRESSION_MARGIN", 0.20)


def _accept_min_gain() -> float:
    """FALLBACK-ONLY noise floor (NOT the primary decision). When the LLM verdict
    GATE is unavailable we still avoid accepting a single-sample lucky flip; the
    real accept/archive/reject judgement is the reasoned verdict reasoning over
    fractional rates + confidence + gradient + collective knowledge. Default 0.5."""
    return _env_float("DARWINX_GATE_ACCEPT_MIN_GAIN", 0.5)


def _confirm_before_parent() -> bool:
    """Require a medium confirmatory avg@k eval before a node's score is trusted
    for best-node / parent / pool steering (DARWINX_GATE_CONFIRM_BEFORE_PARENT=1), so
    a node that won by sampling luck on the tiny mini-eval set can't hijack the
    search. Default off."""
    return _env_on("DARWINX_GATE_CONFIRM_BEFORE_PARENT")


def _confirm_k_samples() -> int:
    """k for the confirm-before-parent / deferred-node avg@k eval. Default 3."""
    return max(1, _env_int("DARWINX_GATE_CONFIRM_K_SAMPLES", 3))


# ── gate_basis: task_mean helpers (R29, R18, R33) ─────────────────────────────
# Read only on the task_mean path; the legacy gate never calls them.

def _resolve_evolve_hooks(config_path: Any):
    """The benchmark's EvolveHooks, from the campaign YAML's ``benchmark.name``, as
    ``(hooks, reason)``.

    ``_launch._benchmark_block`` writes that key and ``codingbench_eval`` reads the same
    one. When the benchmark cannot be resolved (no file, no key, unknown benchmark, a plugin
    that raises) the hooks are the default ``EvolveHooks()``, whose every method is a no-op,
    and ``reason`` says why; the caller warns (or, under ``gate_basis: task_mean``, which
    needs ``sample_scores``, raises). A benchmark that resolves to the default hooks is
    resolved: ``reason`` is None.
    """
    from beagle.benchmarks.base import EvolveHooks
    try:
        import yaml
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001 — unreadable config -> no-op hooks + reason
        return EvolveHooks(), f"cannot read campaign config {config_path}: {exc}"
    bench = raw.get("benchmark") if isinstance(raw, dict) else None
    name = bench.get("name") if isinstance(bench, dict) else None
    if not (isinstance(name, str) and name.strip()):
        return EvolveHooks(), f"campaign config {config_path} has no benchmark.name"
    name = name.strip()
    try:
        from beagle.benchmarks import get as _get_benchmark
        benchmark = _get_benchmark(name)
    except Exception as exc:  # noqa: BLE001 — unknown benchmark -> no-op hooks + reason
        return EvolveHooks(), f"benchmark {name!r} cannot be resolved: {exc}"
    try:
        # The campaign's benchmark block (options included) goes to a benchmark whose
        # evolve_hooks takes it; one written against the no-argument form still resolves.
        import inspect
        takes_block = bool(inspect.signature(benchmark.evolve_hooks).parameters)
        hooks = benchmark.evolve_hooks(dict(bench)) if takes_block else benchmark.evolve_hooks()
    except Exception as exc:  # noqa: BLE001 — a plugin that raises -> no-op hooks + reason
        return EvolveHooks(), f"benchmark {name!r} evolve_hooks() raised: {exc!r}"
    if not isinstance(hooks, EvolveHooks):
        return EvolveHooks(), (f"benchmark {name!r} evolve_hooks() returned "
                               f"{type(hooks).__name__}, not EvolveHooks")
    return hooks, None


def _fullset_eval_configured() -> bool:
    """R33: does this campaign run a per-node full-set eval? Only when the benchmark names a
    full-set scoring list (``benchmark.options.fullset_tasks`` -> DARWINX_EVAL_FULLSET_TASKS,
    set by the launcher). Without one the claimed keep rule is the claimed_verdict rule."""
    return bool(os.environ.get("DARWINX_EVAL_FULLSET_TASKS", "").strip())


def _mean_node_score(result, sample_scores) -> tuple[float | None, dict[str, float]]:
    """R29 node score of an eval: mean over its panel of the per-task mean score.

    Per-task mean score = mean of the job's sample scores (``sample_scores(job_dir)``, the
    benchmark's ``EvolveHooks.sample_scores``). A panel task without scores keeps its rate
    (its mean under a binary grader). (None, {}) when the job has no sample scores at all
    (the eval keeps its own score).
    """
    try:
        from .gate_units import node_score, units_from_scores
        job = getattr(result, "job_dir", None)
        _rates, job_means = units_from_scores(sample_scores(job) if job else {})
    except Exception:  # noqa: BLE001 — scoring must not break an eval row
        return None, {}
    panel = list(getattr(result, "task_names", None) or [])
    if not job_means or not panel:
        return None, {}
    rewards = dict(getattr(result, "task_rewards", None) or {})
    means = {t: float(job_means[t]) if t in job_means else float(rewards.get(t, 0.0))
             for t in panel}
    return node_score(means), means


def _task_pass_counts(raw: Any) -> dict[str, tuple[int, int]]:
    """task -> (passes, n_samples) from an eval's rows, else {}.

    Rows with ``passes``/``n_samples`` give them directly. Rows without, one per trial (a
    task id repeated once per sample), are counted: a sample passes at reward > 0.99. One
    row per task without counts says nothing.
    """
    out: dict[str, tuple[int, int]] = {}
    rows = (raw or {}).get("per_task_results") if isinstance(raw, dict) else None
    trials: dict[str, list[float]] = {}
    for row in rows or []:
        if not isinstance(row, dict) or row.get("task_id") is None:
            continue
        task = str(row["task_id"])
        passes, n = row.get("passes"), row.get("n_samples")
        if isinstance(passes, int) and isinstance(n, int) and n > 0:
            out[task] = (passes, n)
        else:
            try:
                trials.setdefault(task, []).append(float(row.get("reward") or 0.0))
            except (TypeError, ValueError):
                trials.setdefault(task, []).append(0.0)
    for task, rewards in trials.items():
        if task not in out and len(rewards) > 1:
            out[task] = (sum(1 for r in rewards if r > 0.99), len(rewards))
    return out


def _eval_k(counts: dict[str, tuple[int, int]], meta: Any, label: str) -> int | None:
    """Samples per task of one eval: its counts, then a stored ``k``/``_avg_at_k``, then
    an ``@avg<k>`` / ``@k<k>`` label. None when the eval does not say."""
    ns = {n for _p, n in counts.values()}
    if len(ns) == 1:
        return ns.pop()
    if ns:
        return max(ns)
    if isinstance(meta, dict):
        for key in ("k", "_avg_at_k"):
            value = meta.get(key)
            if isinstance(value, int) and value > 0:
                return value
    match = re.search(r"@(?:avg|k)(\d+)\b", str(label or ""))
    return int(match.group(1)) if match else None


def _eval_metadata(node_eval: Any) -> dict:
    raw = getattr(node_eval, "metadata_json", None)
    if isinstance(raw, str) and raw:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}
    value = getattr(node_eval, "metadata", None)
    return value if isinstance(value, dict) else {}


def _collective_knowledge_on() -> bool:
    return _env_on("DARWINX_GATE_COLLECTIVE_KNOWLEDGE")


def _knowledge_gate_on() -> bool:
    """Feed the campaign-wide collective-knowledge digest into the GATE's
    decision evidence (not just the proposer prompt), turning the verdict into a
    collective-knowledge activation function (DARWINX_GATE_KNOWLEDGE_GATE=1)."""
    return _env_on("DARWINX_GATE_KNOWLEDGE_GATE")


_FAILURE_THEME_DIGEST_CACHE: str | None = None


def _failure_theme_digest() -> str:
    """Campaign-wide FAILURE-MODE THEME digest (DARWINX_GATE_FAILURE_THEME=1).

    Classifies the baseline run's failures into themes (wrong-output / timeout-
    setup / timeout-compute / ...) via ``trace_analyzer.failure_mode`` and turns
    the dominant themes into explicit, targetable guidance for the proposer AND
    the GATE — so the search steers at the *theme* ("most gaps are wrong-output:
    get the substance right & verify"; "timeouts are dependency-setup: install
    efficiently") instead of rediscovering it one task at a time. Computed once
    from BASELINE_LOGS/run.json and cached. Fail-safe: never raises; "" on any
    problem or when the flag is off.
    """
    global _FAILURE_THEME_DIGEST_CACHE
    if not _env_on("DARWINX_GATE_FAILURE_THEME"):
        return ""
    if _FAILURE_THEME_DIGEST_CACHE is not None:
        return _FAILURE_THEME_DIGEST_CACHE
    digest = ""
    try:
        import os as _os
        base = (_os.environ.get("BASELINE_LOGS", "") or "").strip()
        run_json = _os.path.join(base, "run.json") if base else ""
        if run_json and _os.path.exists(run_json):
            from dx_trace import failure_mode as _fm
            s = _fm.summarize_run(run_json)
            tally = s.get("theme_tally", {})
            by_task = s.get("by_task", {})
            # tasks whose dominant trial outcome is this theme
            def _tasks_for(mode: str, limit: int = 8) -> list[str]:
                out = []
                for t, modes in by_task.items():
                    if not modes:
                        continue
                    dom = max(modes, key=modes.get)
                    if dom == mode and modes[mode] >= 2:  # a real, repeated pattern
                        out.append(t)
                return sorted(out)[:limit]
            lines = ["CAMPAIGN FAILURE THEMES (diagnosis from the baseline avg@5 run — "
                     "steer your edit at the DOMINANT theme):"]
            wo = _tasks_for("wrong-output")
            if tally.get("wrong-output"):
                lines.append(
                    f"- wrong-output ({tally['wrong-output']} trials, usually the #1 theme): the agent "
                    f"RUNS TO COMPLETION but the grader fails — a CORRECTNESS gap, not speed. "
                    f"e.g. {', '.join(wo) if wo else '(various)'}. Priority: get the SUBSTANCE right "
                    f"(correct algorithm/answer/IDs) and VERIFY against the task's own checks BEFORE "
                    f"finishing; do not stop at plausible-looking output.")
            ts = _tasks_for("timeout-setup")
            if tally.get("timeout-setup"):
                lines.append(
                    f"- timeout-setup ({tally['timeout-setup']} trials): the time budget is burned on "
                    f"DEPENDENCY INSTALL (apt-get/pip). e.g. {', '.join(ts) if ts else '(various)'}. "
                    f"Priority: install efficiently — batch installs, prefer prebuilt wheels/binaries "
                    f"over from-source compiles, check-before-install, avoid redundant `apt-get update`.")
            tc = _tasks_for("timeout-compute")
            if tally.get("timeout-compute"):
                lines.append(
                    f"- timeout-compute ({tally['timeout-compute']} trials): heavy compile/train/sim "
                    f"eats the budget. e.g. {', '.join(tc) if tc else '(various)'}. Priority: choose the "
                    f"fastest correct approach that fits the time budget.")
            # The three themes below were classified but never rendered, so their trials
            # produced no steer at all. On the opencode A0 baseline that silently dropped
            # 27 failing trials across 5 tasks -- and timeout-exploration is the most
            # directly actionable theme there is for a HARNESS: the budget went on finding
            # the code rather than on the task.
            te = _tasks_for("timeout-exploration")
            if tally.get("timeout-exploration"):
                lines.append(
                    f"- timeout-exploration ({tally['timeout-exploration']} trials): the budget went on "
                    f"CODE NAVIGATION (read/grep/glob) rather than on doing the work. "
                    f"e.g. {', '.join(te) if te else '(various)'}. Priority: make LOCATING things "
                    f"cheaper — targeted search over broad repeated reads, symbol/definition lookup, "
                    f"and stop re-reading files already in context. This is a harness affordance, so "
                    f"it is exactly the kind of gap an edit here can close.")
            to = _tasks_for("timeout-other")
            if tally.get("timeout-other"):
                lines.append(
                    f"- timeout-other ({tally['timeout-other']} trials): out of budget with no single "
                    f"dominant activity. e.g. {', '.join(to) if to else '(various)'}. Priority: spend "
                    f"the budget deliberately — decide the approach before acting, and do not leave "
                    f"the finish unverified because time ran out.")
            tl = _tasks_for("tool-error")
            if tally.get("tool-error"):
                lines.append(
                    f"- tool-error ({tally['tool-error']} trials): a TOOL CALL itself failed, which is "
                    f"the harness's own surface rather than the task's difficulty. "
                    f"e.g. {', '.join(tl) if tl else '(various)'}. Priority: make the tool surface "
                    f"survive bad input — validate arguments, and recover from the error instead of "
                    f"abandoning the attempt.")
            if len(lines) > 1:
                digest = "\n".join(lines)
    except Exception:  # noqa: BLE001 — advisory context must never break the loop
        digest = ""
    _FAILURE_THEME_DIGEST_CACHE = digest
    return digest


def _archive_all_on() -> bool:
    """Archive every non-accepted stepping stone (diff + deltas + lesson) as a
    reusable scored node instead of resetting to parent and dropping the work
    (DARWINX_GATE_ARCHIVE_ALL=1). Realizes 'never directly REJECT, archive as needed'.
    Promotion of the shipped best stays strict (clean avg@k win only)."""
    return _env_on("DARWINX_GATE_ARCHIVE_ALL")


def _qd_archive_on() -> bool:
    """Quality-diversity archive (DARWINX_GATE_QD_ARCHIVE=1).

    Keep LOSSY *specialists* — variants that newly solve a claimed task even if
    they regress a guard task — as ARCHIVED nodes carrying their REAL
    solved/improved/regressed sets, so the merge step can recombine complementary
    specialists into a net-positive generalist. Preservation is thereby enforced
    at the MERGE (output) layer, not per-variant, which is what lets the search
    escape a preserve-and-extend plateau.

    Reuses the existing ``archived`` status (already excluded from best/tip, and
    already merge- and parent-eligible), so NO new status wiring is required.
    Default off => byte-identical legacy behavior."""
    return _env_on("DARWINX_GATE_QD_ARCHIVE")


def _qd_solved_threshold() -> float:
    """avg@k pass-rate STRICTLY ABOVE which a claimed task counts as cracked for
    the QD *archive* gate (DARWINX_GATE_QD_SOLVED_THRESHOLD, default 0.0 => any seed).

    This is an ARCHIVE floor, not a merge-trust floor — a deliberately different
    question from the win-counter's majority (>= 0.5) rule. Archiving asks only
    "is there evidence this parent-unsolved residual is crackable, and does this
    node carry the change that did it?" One clean fail->pass on a task the parent
    never solved is real signal, and archiving is safe by construction: `archived`
    nodes are excluded from best/tip and exploit-selection, so a spurious
    specialist costs only a merge attempt, while MISSING a real one forecloses the
    only path off a preserve-and-extend plateau. That asymmetry says archive
    liberally (rate > 0). The stricter confirmation belongs DOWNSTREAM at the
    merge step (re-verify the niche on a consistent task set before it composes
    into a tip) — not here. Raise this knob only if noise floods the archive."""
    return _env_float("DARWINX_GATE_QD_SOLVED_THRESHOLD", 0.0)


def _guard_count(default: int = 3) -> int:
    """Number of regression-guard tasks per node (DARWINX_EVAL_GUARD_COUNT).
    Larger = better regression coverage of the ~84 non-claimed tasks. The legacy
    default was 3 (~3.5% coverage)."""
    return max(0, _env_int("DARWINX_EVAL_GUARD_COUNT", default))


# ─── Configuration ───────────────────────────────────────────────────────


def _stage_timeout(stage: str, default: int) -> int:
    """Per-stage proposer wall-clock cap, overridable by env.

    DARWINX_GATE_<STAGE>_TIMEOUT_S, e.g. DARWINX_GATE_ANALYZE_TIMEOUT_S=3600. Exists because
    a quarter of mini_smoke_0801b's iterations were lost to the analyze stage
    hitting the old hardcoded 1800s, and diagnosing that needs the cap to be a
    dial rather than an edit. Ignores unparseable or non-positive values so a
    typo cannot silently disable the cap entirely.
    """
    raw = os.environ.get(f"DARWINX_GATE_{stage}_TIMEOUT_S", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return default

@dataclass
class PipelineConfig:
    campaign: str
    reports_root: Path
    repo_root: Path
    config_path: Path                  # configs/terminal_bench_2.yaml
    # Optional override for `gh pr create --repo`; if None, gh auto-detects
    # from the submodule's `origin` remote (the recommended path so this
    # works against any fork of monet_code).
    monet_repo_url: str | None = None

    # Subset
    subset_label: str = "full"
    subset_tasks: list[str] = field(default_factory=list)   # [] = full
    adaptive_subset_enabled: bool = True
    adaptive_canary_fraction: float = adaptive_subset.DEFAULT_CANARY_FRACTION
    subset_eval_n_attempts: int = 1
    fullset_eval_n_attempts: int = 2
    # Inner-loop mini-eval samples per task (avg@k denoise). k=1 is the legacy
    # noisy single-trial gate that whipsawed the overnight campaign; k>=3 takes
    # a majority vote so a 4/5 canary no longer false-reverts a real fix and a
    # 2/5 fluke no longer counts as a win. Override via DARWINX_EVAL_MINI_EVAL_K.
    mini_eval_k_samples: int = 3
    # Full-set node scoring metric. "best" = legacy best-of-N (pass@N, which
    # over-reports vs the leaderboard); "avg" = mean reward over
    # ``fullset_eval_k_samples`` samples per task = avg@k, the exact metric the
    # public TB2.1 board reports. Default "best" keeps existing campaigns
    # byte-identical; the v2 launcher sets DARWINX_EVAL_FULLSET_METRIC=avg.
    fullset_eval_metric: str = "best"
    fullset_eval_k_samples: int = 5

    # Selection
    parent_strategy: str = "high_score_few_children"

    # Loop knobs
    max_loop_iters: int = 4
    n_failure_tasks: int = 2

    # Cursor agent
    cursor_model: str = field(default_factory=run_config.load_cursor_model_from_config)
    cursor_timeout_s: int = cursor_agent.DEFAULT_TIMEOUT_S
    cursor_analyze_timeout_s: int | None = None
    cursor_implement_timeout_s: int | None = None
    cursor_review_timeout_s: int | None = DEFAULT_REVIEW_TIMEOUT_S
    cursor_picker_timeout_s: int | None = None

    # Meta-agent (proposer) backend — chosen by env META_AGENT (cursor |
    # monet_code | claude_code; default cursor). The proposer stages dispatch
    # through ``meta_agent.run`` using ``meta_model`` / ``meta_effort`` below; with
    # the default cursor backend those resolve to ``cursor_model`` / None so the
    # call is byte-identical to the pre-dispatch pipeline. Per-backend model +
    # reasoning effort are loaded from the campaign YAML's optional
    # ``claude_code:`` / ``monet_code:`` blocks. cursor effort lives in the model
    # slug (no flag); monet_code / claude_code translate effort to ``--effort``.
    claude_code_model: str = field(default_factory=run_config.load_claude_code_model)
    claude_code_effort: str | None = field(default_factory=run_config.load_claude_code_effort)
    monet_code_model: str | None = field(default_factory=run_config.load_monet_code_model)
    monet_code_effort: str | None = field(default_factory=run_config.load_monet_code_effort)

    # Generalization guard
    guard_enabled: bool = True
    guard_strict: bool = False
    guard_canary_count: int = 1

    # Regression resolver knobs
    # `regression_max_claim`: cap on how many of the parent node's regressed
    # tasks a single resolver pipeline claims (and therefore mini-evals each
    # iteration). 0 / None = no cap; the resolver claims the full regression
    # set so it owns "everything that broke" and the prompt sees all of it.
    # Operators tighten this when per-iteration cost is the bottleneck.
    regression_max_claim: int = 0
    # `resolver_preservation_canary_count`: per-iteration canary count for
    # regression-resolve pipelines (overrides `guard_canary_count`). 0 = use
    # the kind-aware auto default in `_pick_guard_canaries`. The resolver's
    # explicit goal is "no new regressions vs parent", so its canary set is
    # much larger than a normal evolve worker's by default.
    resolver_preservation_canary_count: int = 0
    # Deprecated compatibility knob: kept in configs/CLI output, but resolver
    # mini-eval acceptance now uses the scale-aware rate thresholds below.
    resolver_mini_eval_min_net_gain: int = 1
    # Optional hard cap on canary failures per mini-eval. 0 = no hard cap,
    # use the rate policy only.
    resolver_mini_eval_max_canary_failures: int = 0
    # Scale-aware regression-resolver mini-eval acceptance. Keep an iteration
    # when it fixes a high enough fraction of claimed regressions, breaks only
    # a small fraction of preservation canaries, and maintains a positive
    # normalized margin between the two rates.
    resolver_mini_eval_min_claimed_win_rate: float = 0.50
    resolver_mini_eval_max_canary_failure_rate: float = 0.20
    resolver_mini_eval_min_rate_margin: float = 0.25
    # Final full-eval acceptance for resolver nodes: final score must improve
    # and full-eval improved task count minus regressed task count must meet
    # this threshold.
    resolver_final_min_net_gain: int = 1

    # Misc
    cleanup_worktree: bool = True
    auto_report: bool = False
    baseline_logs: Path | None = None

    # Internal: when True, the orchestrator runs Phases 1+2 only (bootstrap
    # the root and score it) and exits before Phase 3. The supervisor uses
    # this to do a serial bootstrap before spawning N parallel workers, so
    # all N workers see a scored parent and don't race on the baseline.
    bootstrap_only: bool = False

    # Internal: when set, override the auto-generated `pipeline_id`. The
    # supervisor uses this to atomically pre-claim failing tasks under a
    # specific id before the worker starts, so the worker can skip its own
    # parent-selection + claim attempt entirely. None (the default)
    # preserves the standalone-worker behaviour of generating a fresh id
    # inside `SelfEvolvePipeline.__init__`.
    pipeline_id_override: str | None = None

    # Internal: when set, the worker uses this node id directly as its
    # parent and skips the `parent_strategy` machinery entirely. The
    # supervisor sets it to the parent it pre-claimed for this worker,
    # so two siblings spawned in the same instant can't race on the
    # strategy's tiebreak hash and land on the same parent. None (the
    # default) is the standalone-worker path: pick a parent via the
    # configured strategy.
    parent_id_override: str | None = None

    # Internal: normal workers use "evolve"; regression resolver workers reuse
    # this pipeline machinery but create a distinct typed edge and claim tasks
    # from the target node's regressed_tasks list.
    pipeline_kind: str = "evolve"

    # ── OSWorld-V2 integration fields (docs/darwinx-configuration.md) ─────────────────────────
    # Declared here so the launcher can pass them as hparams; every default reproduces the
    # behaviour this pipeline had before they existed; each is read only when set away from it.
    # Gate and keep rules.
    gate_basis: str = "legacy"                    # "legacy" | "task_mean"
    final_keep_rule: str = "score"                # "score" | "claimed"
    gate_tolerance: str = "fixed"                 # "fixed" | "parent_sd"
    canary_escalate_k: int | None = None
    escalate_claimed: bool = False
    rerun_allzero_parent_min: float | None = None
    claim_active_failing_only: bool = False
    task_id_match: str = "substring"             # "substring" | "token"
    step_error_tolerance: int = 0
    infra_abort_rate: float | None = None         # None = no baseline infra abort
    # Canaries and held-out tasks.
    guard_canary_tasks: list[str] = field(default_factory=list)
    lineage_heldout_tasks: list[str] | None = None
    lineage_heldout_source: str = "config"
    lineage_heldout_pending: list[str] | None = None
    lineage_heldout_append: list[str] | None = None
    lineage_root_commit: str | None = None
    lineage_results_root: str | None = None       # None = scan this run's reports_root only
    baseline_from: Any = None                     # str | list[str] | None
    # Proposer evidence and lineage memory.
    lineage_history: bool = False
    near_miss_repair: bool = False
    self_contrast_traces: bool = False
    failing_claimed_traces: bool = False
    teacher_corpus: str | None = None
    teacher_sources: str = "self"                 # "self" | "all"
    teacher_exclude: list[str] | None = None
    prompt_dir: str | None = None
    # Proposer sandbox.
    proposer_sandbox: bool = False
    sandbox_hide_paths: list[str] = field(default_factory=list)
    sandbox_strip_globs: list[str] = field(default_factory=list)
    # Lane selection (skill / code / env nodes).
    skill_rate: float | None = None
    env_rate: float | None = None
    env_target: str | None = None
    env_target_doc: str | None = None
    code_theme: str | None = None
    code_trace: str | None = None

    @property
    def analyze_timeout_s(self) -> int:
        return _stage_timeout("ANALYZE", self.cursor_analyze_timeout_s or self.cursor_timeout_s)

    @property
    def implement_timeout_s(self) -> int:
        return _stage_timeout("IMPLEMENT", self.cursor_implement_timeout_s or self.cursor_timeout_s)

    @property
    def review_timeout_s(self) -> int:
        return _stage_timeout("REVIEW", self.cursor_review_timeout_s or self.cursor_timeout_s)

    @property
    def picker_timeout_s(self) -> int:
        return _stage_timeout("PICKER", self.cursor_picker_timeout_s or self.cursor_timeout_s)

    @property
    def meta_backend(self) -> str:
        """Active proposer backend: cursor | monet_code | claude_code (env META_AGENT)."""
        return meta_agent.active_backend()

    @property
    def meta_model(self) -> str:
        """Model for the active proposer backend (passed to ``meta_agent.run``)."""
        backend = self.meta_backend
        if backend == "claude_code":
            return self.claude_code_model
        if backend == "monet_code":
            return self.monet_code_model or self.cursor_model
        return self.cursor_model

    @property
    def meta_effort(self) -> str | None:
        """Reasoning effort for the active proposer backend. None for cursor
        (its effort is encoded in the model slug, not a flag)."""
        backend = self.meta_backend
        if backend == "claude_code":
            return self.claude_code_effort
        if backend == "monet_code":
            return self.monet_code_effort
        return None


# ─── Iteration outcome ──────────────────────────────────────────────────


@dataclass
class IterationOutcome:
    iteration: int
    committed_shas: list[str] = field(default_factory=list)
    mini_eval_job_dir: Path | None = None
    rewards_per_task: dict[str, float] = field(default_factory=dict)
    # Graded k-sample pass-rate per task (0..1) BEFORE the majority-vote
    # binarization in rewards_per_task. This is the MOSS-style progress signal:
    # it lets the picker/next-iteration see a task move 0/3 -> 1/3 -> 2/3 as
    # real progress instead of a flat 0 until it fully flips. Same data, just
    # not thrown away by the >=0.5 vote. (== the best-of-k consistency signal.)
    pass_rates_per_task: dict[str, float] = field(default_factory=dict)
    canary_tasks: list[str] = field(default_factory=list)
    preservation_tasks: list[str] = field(default_factory=list)
    canary_passed: bool = True
    guard_violations: list[generalization.Violation] = field(default_factory=list)
    reverted: bool = False
    reason: str = ""
    review_duration_ms: int = 0
    review_error: str | None = None
    mini_eval_score: float | None = None
    mini_eval_n_trials: int | None = None
    mini_eval_n_errors: int | None = None
    failed_canary_tasks: list[str] = field(default_factory=list)
    mini_eval_net_gain: int | None = None
    # gate_basis: task_mean only (left empty on the legacy gate). The mean of each task's
    # sample scores, which that gate compares (R29), and the sample scores behind it.
    partial_means_per_task: dict[str, float] = field(default_factory=dict)
    scores_per_task: dict[str, list[float]] = field(default_factory=dict)
    # Why an escalation was skipped (R51/R63), and the raw (child, parent) samples of an
    # escalated task before pooling (R63); both printed in the gate record.
    escalation_notes: dict[str, str] = field(default_factory=dict)
    escalation_raw: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)

    def both_targets_pass(self, targets: list[str]) -> bool:
        return all(self.rewards_per_task.get(t, 0.0) >= 1.0 for t in targets)

    def preservation_passed(self) -> bool:
        return all(self.rewards_per_task.get(t, 0.0) >= 1.0 for t in self.preservation_tasks)

    @property
    def review_timed_out(self) -> bool:
        return bool(self.review_error and "timed out" in self.review_error.lower())


@dataclass(frozen=True)
class ResolverMiniEvalStats:
    claimed_total: int
    claimed_wins: int
    canary_total: int
    canary_failures: int
    claimed_win_rate: float
    canary_failure_rate: float
    rate_margin: float
    net_gain: int


# ─── Logger ─────────────────────────────────────────────────────────────


# Minimum length below which a plan body is treated as junk by the analyze
# step's sanity check. The analyze prompt intentionally does not prescribe a
# rigid output structure, so length is the only cheap guard here; it catches
# the failure mode where cursor-agent emitted a placeholder via CreatePlan and
# then never wrote a real final assistant text.
_MIN_PLAN_TEXT_CHARS = 200


def _invalid_plan_reasons(text: str | None) -> list[str]:
    """Return human-readable reasons an analyze plan fails the sanity check."""
    raw = text or ""
    s = raw.strip()
    reasons: list[str] = []
    if len(s) < _MIN_PLAN_TEXT_CHARS:
        reasons.append(f"too short ({len(s)} < {_MIN_PLAN_TEXT_CHARS} chars)")
    return reasons


def _looks_like_real_plan(text: str | None) -> bool:
    """True when `text` is long enough to plausibly be an analyze-step plan."""
    return not _invalid_plan_reasons(text)


def load_stage_reads(log_path: Path, *, claude_code: bool = False) -> tuple[list, str | None]:
    """``proposer_sandbox``: tool rows from a stage log and every retried attempt's log.

    A retry moves the earlier attempt's log to ``<stem>.attempt<n><suffix>``
    (``edit_driver.keep_attempt_log``); a denied read in any attempt must still
    reject the stage. An unreadable log is ``unaudited``. With ``claude_code``
    (the proposer is the Claude Code editor), a final log with no ``tool_use``
    event is ``unaudited`` too: the parser does not know that stream.
    """
    from beagle.agents.core.edit_driver import attempt_logs

    from .sandbox import files_from_log, has_claude_tool_events
    path = Path(log_path)
    rows: list = []
    try:
        for item in [*attempt_logs(path), path]:
            if item.is_file():
                text = item.read_text(errors="replace")
                if claude_code and item == path and not has_claude_tool_events(text):
                    # Fail closed on the final attempt. An earlier attempt that died
                    # before any tool call is parsed as usual.
                    return [], "unaudited"
                rows.extend(files_from_log(text))
    except OSError:
        return [], "unaudited"
    return rows, None


def _make_logger(name: str, log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Avoid double handlers if called twice for the same name.
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


# ─── Orchestrator ───────────────────────────────────────────────────────


class SelfEvolvePipeline:
    """One pipeline = one parent → one child node attempt."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        # Rebuild the injected evolver, if the campaign names one. This has to happen
        # per process, not once at launch: the supervisor spawns each pipeline as a
        # separate worker, and a Python object injected in the parent does not survive
        # the process boundary. Every worker therefore constructs this class, which
        # makes it the one reliable place to re-establish the seam. No-op (returns None)
        # for campaigns that don't name an evolver, so the native proposer is unaffected.
        run_config.apply_driver_knobs(cfg.config_path)
        run_config.activate_evolver_from_config(cfg.config_path)
        # The benchmark's seams (beagle.benchmarks.base.EvolveHooks), resolved once from the
        # campaign YAML's benchmark.name. Unresolved -> the no-op defaults and a warning
        # (below, once the logger exists); under gate_basis: task_mean, which needs
        # sample_scores, an unresolved benchmark is an error.
        self._hooks, hooks_unresolved = _resolve_evolve_hooks(cfg.config_path)
        if hooks_unresolved and cfg.gate_basis == "task_mean":
            raise ValueError(
                f"gate_basis: task_mean needs the benchmark's EvolveHooks.sample_scores, "
                f"but the benchmark is unresolved: {hooks_unresolved}"
            )
        if (cfg.env_rate is not None and float(cfg.env_rate) > 0.0
                and self.hooks.lane_scope("env") is None):
            raise ValueError(
                "env_rate > 0 needs the benchmark's EvolveHooks.lane_scope('env') (the env lane's "
                "scope and repro tree), but the benchmark gives none"
            )
        if cfg.proposer_sandbox and (
                (cfg.env_rate is not None and float(cfg.env_rate) > 0.0)
                or (cfg.skill_rate is not None and float(cfg.skill_rate) < 1.0)):
            # The sandbox binds only the skill directory back into the worktree; the code and env
            # lane trees are stripped copies with no copy-back (as in osworld-v2), so a code or
            # env node's edits would be dropped without a trace.
            raise ValueError(
                "proposer_sandbox supports skill nodes only: a code or env node's edits stay in the "
                "sandbox's copy of the lane tree and never reach the worktree; set env_rate to 0 "
                "and skill_rate to 1 (or unset), or turn proposer_sandbox off"
            )
        # The supervisor pre-claims tasks against a specific pipeline_id, then
        # spawns the worker with `--pipeline-id <id>`. Honor that override so
        # the worker's claim-table reads see the supervisor's pre-claimed rows
        # as belonging to "us". Standalone runs (no override) keep the
        # historical behaviour of generating a fresh id.
        self.pipeline_id = cfg.pipeline_id_override or tree.new_id()
        self.campaign_dir = tree.campaign_root(cfg.reports_root, cfg.campaign)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = tree.db_path_for(cfg.reports_root, cfg.campaign)
        self.conn = tree.connect(self.db_path)

        self.pipeline_log_dir = tree.pipeline_dir(cfg.reports_root, cfg.campaign, self.pipeline_id)
        self.pipeline_log_dir.mkdir(parents=True, exist_ok=True)
        self.run_log_path = self.pipeline_log_dir / "run.log"
        self.cursor_log_dir = self.pipeline_log_dir / "cursor"
        self.cursor_log_dir.mkdir(parents=True, exist_ok=True)

        self.prompts_dir_path = tree.prompts_dir(cfg.reports_root, cfg.campaign, self.pipeline_id)
        self.prompts_dir_path.mkdir(parents=True, exist_ok=True)

        self.log = _make_logger(f"selfevolve.{self.pipeline_id}", self.run_log_path)
        if hooks_unresolved:
            self.log.warning("benchmark EvolveHooks unresolved, using the no-op defaults: %s",
                             hooks_unresolved)

        # Filled in by phases.
        self.parent_node: tree.Node | None = None
        self.child_node: tree.Node | None = None
        self.worktree: worktree.Worktree | None = None
        self.claimed_tasks: list[str] = []
        self.passing_for_canary: list[str] = []
        self.iterations: list[IterationOutcome] = []
        #: Consecutive iterations whose analyze stage could not reach the
        #: proposer's model. Reset by any failure that is not a transport fault,
        #: so a slow or weak proposal never trips the abort.
        self._transport_failures = 0
        self.guard_violated_ever: bool = False
        # Sticky canary for `regression_resolve` pipelines: any parent-solved
        # task that fails (reward < 1.0) in any iteration's mini-eval gets
        # promoted into the canary set for every subsequent iteration of this
        # pipeline. Maps task name -> iteration first observed broken, used
        # for oldest-first eviction when the set hits `_STICKY_CANARY_MAX`.
        # Empty for non-resolver pipelines.
        self._sticky_canary: dict[str, int] = {}
        # Preflight short-circuit. Set by `_phase1_prepare` when N parallel
        # workers race for a tiny failing-task pool and this one would
        # otherwise pay ~1-2 min of worktree setup just to discover its
        # claim attempt comes up empty. When True, `run()` skips Phases
        # 2-4 and marks the pipeline `no_change` immediately.
        self._preflight_no_work: bool = False
        # PRUNE lottery result, resolved once on first use. Prompt selection, the
        # deletion-guard bypass, and the acceptance carve-out all read it, and a
        # re-draw between those points would produce an incoherent node (pruning
        # prompt, additive gate), so it must be decided exactly once.
        self._prune_node: bool | None = None

    @property
    def hooks(self):
        """The benchmark's EvolveHooks (set in ``__init__``). An object built without
        ``__init__`` (``object.__new__``, as tests and the golden harness do) gets the no-op
        defaults."""
        hooks = self.__dict__.get("_hooks")
        if hooks is None:
            from beagle.benchmarks.base import EvolveHooks
            hooks = EvolveHooks()
        return hooks

    @contextmanager
    def _heartbeat_during_eval(self, label: str):
        """Keep this pipeline fresh while a blocking Harbor subprocess runs."""
        db_path = getattr(self, "db_path", None)
        if db_path is None:
            tree.heartbeat(self.conn, self.pipeline_id)
            try:
                yield
            finally:
                tree.heartbeat(self.conn, self.pipeline_id)
            return

        stop = threading.Event()
        interval_s = _eval_heartbeat_interval_s()

        def _beat_loop() -> None:
            conn = tree.connect(db_path)
            try:
                while not stop.wait(interval_s):
                    try:
                        tree.heartbeat(conn, self.pipeline_id)
                    except Exception:
                        self.log.debug(
                            "heartbeat failed during %s", label, exc_info=True,
                        )
            finally:
                conn.close()

        tree.heartbeat(self.conn, self.pipeline_id)
        thread = threading.Thread(
            target=_beat_loop,
            name=f"selfevolve-heartbeat-{self.pipeline_id}",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5)
            tree.heartbeat(self.conn, self.pipeline_id)

    def _search_eval(self, node: tree.Node | None = None) -> tree.NodeEval | None:
        node = node or self.parent_node
        if node is None:
            return None
        return tree.node_search_eval(
            self.conn, campaign=self.cfg.campaign, node_id=node.id,
        )

    def _search_score(self, node: tree.Node | None = None) -> float | None:
        ev = self._search_eval(node)
        return ev.score if ev else None

    def _node_solved_tasks(self, node: tree.Node) -> list[str]:
        ev = self._search_eval(node)
        return ev.solved_tasks if ev else node.solved_tasks

    def _preservation_solved_pool(self, node: tree.Node) -> list[str]:
        """Tasks the equivalence gate must verify are preserved in the child.

        The adaptive-subset harness only re-measures a fixed ~10% canary
        sample of the root's solved tasks (``adaptive_subset.py``), so a
        subset-evaluated parent's recorded ``solved_tasks`` is that thin
        canary shadow (e.g. 7 of 61), NOT the agent's true capability set.
        Feeding the shadow to the gate caps ``coverage_sizer`` at ~7 probes
        and leaves the other ~54 solved tasks permanently un-probeable — the
        structural blind spot that lets a global diff regress unprobed tasks
        (see ``coverage_sizer.py`` docstring, v7 ``c22ff235``).

        Our diff-based preservation gate takes priority over the baseline
        subset sampler: probe against the lineage's FULL known-solved set =
        the parent's measured solves UNION the root's full-eval solves. The
        coverage sizer then scales K with the diff's blast radius over the
        real pool, and the LLM verdict only hard-rejects failures it can
        attribute to the diff (inherited/unrelated failures degrade to
        INCONCLUSIVE), so widening the pool cannot manufacture false rejects.

        Disable via ``DARWINX_GATE_FULL_SOLVED_PRESERVATION=0`` to restore the
        legacy parent-only (canary-shadow) pool.
        """
        pool: list[str] = [t for t in (self._node_solved_tasks(node) or []) if t]
        seen = set(pool)
        if os.environ.get(
            "DARWINX_GATE_FULL_SOLVED_PRESERVATION", "1"
        ).strip().lower() in {"0", "false", "no", "off"}:
            return pool
        try:
            root_eval = tree.root_full_eval(self.conn, campaign=self.cfg.campaign)
        except Exception as e:  # noqa: BLE001 — gate must never crash the pipeline
            self.log.warning("preservation pool: root_full_eval failed (%s)", e)
            root_eval = None
        if root_eval is not None:
            for t in (root_eval.solved_tasks or []):
                if t and t not in seen:
                    seen.add(t)
                    pool.append(t)
        return pool

    def _node_failed_tasks(self, node: tree.Node) -> list[str]:
        ev = self._search_eval(node)
        return ev.failed_tasks if ev else node.failed_tasks

    def _node_partially_solved_tasks(self, node: tree.Node) -> list[str]:
        ev = self._search_eval(node)
        return ev.partially_solved_tasks if ev else node.partially_solved_tasks

    def _node_improved_tasks(self, node: tree.Node) -> list[str]:
        ev = self._search_eval(node)
        return ev.improved_tasks if ev else node.improved_tasks

    def _node_regressed_tasks(self, node: tree.Node) -> list[str]:
        ev = self._search_eval(node)
        return ev.regressed_tasks if ev else node.regressed_tasks

    def _node_eval_job_path(self, node: tree.Node) -> str | None:
        ev = self._search_eval(node)
        return ev.job_log_path if ev else node.job_log_path

    def _adaptive_subset_for_root(
        self,
        root_eval: eval_runner.EvalResult | tree.NodeEval,
        *,
        root_node_id: str,
    ) -> adaptive_subset.AdaptiveSubset:
        if isinstance(root_eval, eval_runner.EvalResult):
            return adaptive_subset.build_from_eval_result(
                root_eval,
                campaign=self.cfg.campaign,
                root_node_id=root_node_id,
                canary_fraction=self.cfg.adaptive_canary_fraction,
            )
        return adaptive_subset.build_from_node_eval(
            root_eval,
            campaign=self.cfg.campaign,
            root_node_id=root_node_id,
            canary_fraction=self.cfg.adaptive_canary_fraction,
        )

    def _adaptive_eval_tasks(self) -> list[str]:
        root_eval = tree.root_full_eval(self.conn, campaign=self.cfg.campaign)
        if root_eval is None:
            return list(self.cfg.subset_tasks)
        subset = self._adaptive_subset_for_root(root_eval, root_node_id=root_eval.node_id)
        return subset.tasks

    def _parent_unsolved_for_deltas(
        self, *, parent_solved: list[str], parent_unsolved: list[str],
    ) -> list[str]:
        """Parent's not-solved set, widened by this pipeline's claimed tasks.

        Claimed tasks come off the failing-task pool, so the parent does not
        solve them by construction. Its own eval panel is a narrow adaptive
        slice that usually omits them entirely, so a child's real claimed-task
        win appeared in neither `parent_solved` nor `parent_unsolved` and
        `task_deltas` scored it as zero improvement — while guard-panel losses
        still counted, since those tasks *are* in `parent_solved`. That
        asymmetry (wins invisible, losses visible) left `improved_tasks` empty
        on every specialist and starved the QD archive of its whole purpose.
        """
        solved = set(parent_solved)
        return list(dict.fromkeys(
            list(parent_unsolved)
            + [t for t in (self.claimed_tasks or []) if t not in solved]
        ))

    def _claimed_mini_rewards(self) -> dict[str, float]:
        """Best mini-eval reward per claimed task across this pipeline's iterations."""
        best: dict[str, float] = {}
        for (raw,) in self.conn.execute(
            "SELECT claimed_rewards_json FROM iteration_outcomes WHERE pipeline_id = ?",
            (self.pipeline_id,),
        ):
            for task, reward in (json.loads(raw or "{}") or {}).items():
                if reward is not None:
                    best[task] = max(best.get(task, 0.0), float(reward))
        return best

    def _propagate_claimed_wins(self, final: eval_runner.EvalResult) -> None:
        """Surface a claimed-task win the final eval did not measure (R9(a)).

        A task the final eval measured keeps its final value: the mini-eval never
        overrides it (a claimed task at 1/5 in the final panel was recorded solved from a
        4/5 mini-eval). Only a claimed task missing from the final panel is propagated, at
        its mini-eval reward, and only when that reward is a win (>= 1.0). Additive and
        guarded: a failure degrades to no-op.
        """
        try:
            measured = set(final.task_names or []) | set(final.task_rewards or {})
            claimed = set(self.claimed_tasks or [])
            wins = {
                t: r for t, r in self._claimed_mini_rewards().items()
                if t in claimed and r >= 1.0
            }
            skipped = sorted(t for t in wins if t in measured)
            surfaced = {t: r for t, r in wins.items() if t not in measured}
            if surfaced:
                final.solved_tasks = sorted(set(final.solved_tasks) | set(surfaced))
                final.task_rewards = {**(final.task_rewards or {}), **surfaced}
                final.unsolved_tasks = [
                    t for t in (final.unsolved_tasks or []) if t not in surfaced
                ]
            if surfaced or skipped:
                self.log.info(
                    "claimed-win propagation: surfaced %s skipped (measured in final) %s",
                    sorted(surfaced), skipped,
                )
        except Exception as _e:  # noqa: BLE001 — degrades to no-op
            self.log.warning("claimed-win propagation skipped: %s", _e)

    # ── gate_basis: task_mean at finalize (R9(b), R18, R29, R33, R37, R42, R66) ────────────

    def _task_mean_eval_score(self, result, metadata: dict[str, Any]) -> float | None:
        """The score an eval row stores under task_mean: the mean of per-task mean scores
        (R29/R37), with the pass-rate score, the per-task means and the true per-sample
        counts (R18) in the metadata. A job without sample scores keeps its own score."""
        score = result.score
        mean_score, means = _mean_node_score(result, self.hooks.sample_scores)
        if mean_score is not None:
            metadata.setdefault("pass_rate_score", getattr(result, "pass_rate_score", result.score))
            metadata.setdefault("task_mean_scores", {t: round(v, 6) for t, v in means.items()})
            score = mean_score
        counts = _task_pass_counts(getattr(result, "raw", None))
        if counts:
            # The true per-sample counts and k, for when this node is a parent (R18).
            metadata.setdefault("task_passes", {t: [p, n] for t, (p, n) in counts.items()})
            metadata.setdefault("k", _eval_k(counts, None, ""))
        return score

    def _claimed_task_deltas(
        self,
        *,
        final: eval_runner.EvalResult,
        parent_eval: tree.NodeEval | None,
        parent_solved: list[str],
    ) -> tuple[list[str], list[str]]:
        """Improved/regressed for ``_finalize``: claimed tasks by mean score, canary drops.

        Claimed task (R29/R37, means from ``_final_claimed_means``): improved when
        ``gate_units.claim_rose(child, parent)``; regressed when child < parent - tol. A
        parent with no score for a claimed task counts as 1.0 if it is in the parent's solved
        set and 0.0 otherwise. A claimed task the child has no score for is in neither list.

        Any other task (a canary) is never improved. It is regressed when the parent solved
        it and the child no longer does.
        """
        from .gate_units import claim_rose
        claimed = list(dict.fromkeys(self.claimed_tasks or []))
        claimed_set = set(claimed)
        child_means, parent_means = self._final_claimed_means(
            final=final, parent_eval=parent_eval, parent_solved=parent_solved,
        )
        tol = self._final_claim_tolerances(parent_eval, claimed)
        improved: list[str] = []
        regressed: list[str] = []
        for task in claimed:
            if task not in child_means:
                continue
            child, parent = child_means[task], parent_means[task]
            if claim_rose(child, parent):
                improved.append(task)
            elif child < parent - tol[task] - 1e-9:
                regressed.append(task)
        _, canary_regressed = tree.task_deltas(
            parent_solved=[t for t in parent_solved if t not in claimed_set],
            parent_unsolved=[],
            child_solved=list(final.solved_tasks),
            child_unsolved=[
                t for t in final.failed_task_names if t not in claimed_set
            ],
        )
        regressed += [t for t in canary_regressed if t not in regressed]
        self.log.info(
            "claimed-task deltas (mean score child vs parent): improved %s regressed %s "
            "(canary regressed %s) tol %s",
            improved, regressed, canary_regressed, {t: round(v, 3) for t, v in tol.items()},
        )
        return improved, regressed

    def _final_claimed_means(
        self,
        *,
        final: eval_runner.EvalResult,
        parent_eval: tree.NodeEval | None,
        parent_solved: list[str],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """(child, parent) mean score of each claimed task the child measured (R29).

        Child: the final job's sample scores. Parent: the sample scores of the stored eval
        its rates come from (``job_log_path``). A side without scores for a task uses its
        rate (the mean under a binary grader); a parent with neither counts 1.0 if the task
        is in its solved set, else 0.0.
        """
        from .gate_units import units_from_scores
        child_rates = dict(final.task_rewards or {})
        parent_rates = dict(getattr(parent_eval, "task_rewards", None) or {})
        child_job_means = self._final_child_means(final)
        _r, parent_job_means = units_from_scores(
            self._job_scores(getattr(parent_eval, "job_log_path", None)))
        solved = set(parent_solved or [])
        child: dict[str, float] = {}
        parent: dict[str, float] = {}
        for task in dict.fromkeys(self.claimed_tasks or []):
            if task in child_job_means:
                child[task] = float(child_job_means[task])
            elif task in child_rates:
                child[task] = float(child_rates[task])
            else:
                continue
            if task in parent_job_means:
                parent[task] = float(parent_job_means[task])
            elif task in parent_rates:
                parent[task] = float(parent_rates[task])
            else:
                parent[task] = 1.0 if task in solved else 0.0
        return child, parent

    def _final_child_means(self, final) -> dict[str, float]:
        """The final job's per-task mean scores, with R66 re-run samples replacing a suspected
        infra all-zero task."""
        from .gate_units import pass_and_partial, units_from_scores
        _r, means = units_from_scores(self._job_scores(getattr(final, "job_dir", None)))
        for task, scores in (self.__dict__.get("_final_rerun") or {}).items():
            means[task] = pass_and_partial(scores)[1]
        return means

    def _final_suspected_infra(self, final, parent_eval) -> None:
        """R66 at finalize: re-run suspected-infra all-zero tasks of the final job once; the
        replacements feed _final_child_means; the lines go to final_suspected_infra.txt."""
        from .gate_units import pass_and_partial, units_from_scores
        self._final_rerun = {}
        self._pooled_parent = {}          # no escalation resamples outlive their iteration
        try:
            _r, parent_means = units_from_scores(
                self._job_scores(getattr(parent_eval, "job_log_path", None)))

            def parent_mean_of(task: str):
                if task in parent_means:
                    return parent_means[task]
                scores = self._parent_ksample_scores(task)[0]
                return pass_and_partial(scores)[1] if scores else None

            self._final_rerun, lines = self._rerun_suspected_infra(
                getattr(final, "job_dir", None), list(final.task_names or self.claimed_tasks or []),
                parent_mean_of=parent_mean_of, iteration=0, suffix="_final_rerun_infra")
        except Exception as exc:  # noqa: BLE001
            self.log.warning("final suspected-infra check failed: %s", exc)
            return
        if lines:
            try:
                self._write_stage("final_suspected_infra.txt", "\n".join(lines))
            except Exception as exc:  # noqa: BLE001
                self.log.warning("final_suspected_infra.txt not written: %s", exc)

    def _final_claim_tolerances(self, parent_eval, tasks) -> dict[str, float]:
        """R42: per claimed task "down" tolerance at finalize, from the parent's stored samples
        (the same job the parent means come from); 0.05 each in fixed mode."""
        from .gate_units import claim_tolerance
        mode = self._gate_tolerance()
        scores = (self._job_scores(getattr(parent_eval, "job_log_path", None))
                  if mode == "parent_sd" else {})
        return {t: claim_tolerance(scores.get(t) or [], mode) for t in tasks}

    def _claimed_passes_improved(
        self,
        *,
        final: eval_runner.EvalResult,
        parent_eval: tree.NodeEval | None,
        parent_solved: list[str],
    ) -> bool:
        """The ``improved`` flag of ``_finalize`` under ``final_keep_rule: claimed``.

        Every canary must hold its floor on mean score (child mean >= parent mean -
        margin). The claimed rule depends on the campaign (R33):
        - no per-node full-set eval configured: ``claimed_verdict == "keep"`` (every
          claimed mean >= parent - tol, one up per ``claim_rose``);
        - a full-set eval configured: the claimed means' sum up by >= 0.10 (R29).
        run.log prints ``keep rule: ...``. The pass counts are logged for reporting only.

        Pass count of a task (R18), first source that has it:
        (a) the final job's samples, ``self.hooks.sample_scores(final.job_dir)``: a pass is a
            sample > 0.99 and n = the number of samples (the job's true k);
        (b) the eval's rows (``passes``/``n_samples`` or one row per trial, ``_task_pass_counts``);
        (c)/(d) round(rate * k), k = the job's samples per task from (a)/(b), else its stored
            ``k``/``_avg_at_k`` or ``@avg<k>`` label (``_eval_k``); the confirm-k knob only
            when none of these says.
        The parent: the counts its stored eval recorded, else ``sample_scores`` on its eval job
        dir, else round(rate * k) with its own k, else the child's k. A parent with no rate
        counts k passes if the task is in its solved set, else 0.

        Canaries are the final-panel tasks that are not claimed; one with no parent rate is
        not a drop.
        """
        claimed = list(dict.fromkeys(self.claimed_tasks or []))
        claimed_set = set(claimed)
        child_rates = dict(final.task_rewards or {})
        parent_rates = dict(getattr(parent_eval, "task_rewards", None) or {})
        parent_solved_set = set(parent_solved)
        from .gate_units import PASS_ABOVE

        def counts_from_scores(job) -> dict[str, tuple[int, int]]:
            return {t: (sum(1 for v in vals if v > PASS_ABOVE), len(vals))
                    for t, vals in self._job_scores(job).items()}

        child_counts = {
            **_task_pass_counts(getattr(final, "raw", None)),
            **counts_from_scores(getattr(final, "job_dir", None)),
        }
        k = _eval_k(child_counts, getattr(final, "raw", None), getattr(final, "subset", ""))
        parent_meta = _eval_metadata(parent_eval)
        parent_counts = {
            **counts_from_scores(getattr(parent_eval, "job_log_path", None)),
            **{str(t): (int(v[0]), int(v[1]))
               for t, v in (parent_meta.get("task_passes") or {}).items()},
        }
        parent_k = _eval_k(
            parent_counts, parent_meta, getattr(parent_eval, "subset_label", "") or "",
        ) or k
        k = k or _confirm_k_samples()
        parent_k = parent_k or k

        def child_passes_of(task: str) -> int:
            if task in child_counts:
                return child_counts[task][0]
            return round(float(child_rates[task]) * k)

        def parent_passes_of(task: str) -> int:
            if task in parent_counts:
                return parent_counts[task][0]
            if task in parent_rates:
                return round(float(parent_rates[task]) * parent_k)
            return parent_k if task in parent_solved_set else 0

        from .gate_units import (
            canary_holds,
            claimed_sum_improved,
            claimed_verdict,
            units_from_scores,
        )
        measured = [t for t in claimed if t in child_rates]
        child_passes = sum(child_passes_of(t) for t in measured)
        parent_passes = sum(parent_passes_of(t) for t in measured)
        child_means, parent_means = self._final_claimed_means(
            final=final, parent_eval=parent_eval, parent_solved=parent_solved,
        )
        child_job_means = self._final_child_means(final)
        _r, parent_job_means = units_from_scores(
            self._job_scores(getattr(parent_eval, "job_log_path", None)))
        margin = _regression_margin()
        below_floor: list[str] = []
        for task in final.task_names or []:
            if task in claimed_set or task not in child_rates or task not in parent_rates:
                continue
            c = float(child_job_means.get(task, child_rates[task]))
            p = float(parent_job_means.get(task, parent_rates[task]))
            if not canary_holds(c, p, margin):
                below_floor.append(task)
        if _fullset_eval_configured():
            rule = "claimed sum +0.10"
            claimed_ok = bool(child_means) and claimed_sum_improved(child_means, parent_means)
        else:
            # R33: no per-node full-set eval, so keep = the claimed_verdict rule (no sum clause).
            rule = "claimed_verdict (no fullset)"
            tol = self._final_claim_tolerances(parent_eval, list(child_means))
            self.log.info("claimed tol %s (%s)", {t: round(v, 3) for t, v in tol.items()},
                          self._gate_tolerance())
            claimed_ok = bool(child_means) and \
                claimed_verdict(child_means, parent_means, tol)[0] == "keep"
        improved = claimed_ok and not below_floor
        self.log.info(
            "claimed passes (child k=%d, parent k=%d): child %d/%d parent %d/%d over %s "
            "(reporting); claimed means child %s parent %s (sum %.3f vs %.3f); "
            "canaries below floor on mean (margin %.2f) %s -> improved=%s",
            k, parent_k, child_passes, k * len(measured), parent_passes, parent_k * len(measured),
            measured, {t: round(v, 3) for t, v in child_means.items()},
            {t: round(v, 3) for t, v in parent_means.items()},
            sum(child_means.values()), sum(parent_means.values()),
            margin, below_floor, improved,
        )
        self.log.info("keep rule: %s", rule)
        return improved

    def _persist_node_eval_result(
        self,
        *,
        node_id: str,
        eval_kind: str,
        result: eval_runner.EvalResult,
        parent_eval: tree.NodeEval | None = None,
        metadata: dict[str, Any] | None = None,
        deltas: tuple[list[str], list[str]] | None = None,
    ) -> tree.NodeEval:
        child_solved = list(result.solved_tasks)
        child_unsolved = list(result.unsolved_tasks)
        child_partial = list(result.partially_solved_tasks)
        child_failed = list(result.failed_task_names)
        if parent_eval is None:
            improved_tasks: list[str] = []
            regressed_tasks: list[str] = []
        else:
            improved_tasks, regressed_tasks = tree.task_deltas(
                parent_solved=parent_eval.solved_tasks,
                parent_unsolved=self._parent_unsolved_for_deltas(
                    parent_solved=parent_eval.solved_tasks,
                    parent_unsolved=parent_eval.failed_tasks,
                ),
                child_solved=child_solved,
                child_unsolved=child_failed,
            )
        if self.cfg.gate_basis == "task_mean" and deltas is not None:
            # The caller already computed them (``_finalize``: claimed tasks by mean score,
            # canary drops).
            improved_tasks, regressed_tasks = list(deltas[0]), list(deltas[1])
        # Stamp every eval row with the identity of the panel it was scored on.
        # A curve is only readable if its points share a denominator, and the
        # way that fails is silent: mini_dev_0801's one apparent improvement was
        # 2/12 becoming 2/6. Recorded here rather than at the call sites because
        # the baseline anchors the curve, and it was the single row that had no
        # digest -- so the comparison that matters most, first child against
        # baseline, was the one that could not be checked.
        panel = list(result.task_names)
        metadata = dict(metadata or {})
        metadata.setdefault("panel_digest", _panel_digest(panel))
        metadata.setdefault("panel_size", len(panel))
        if self.cfg.lineage_history:
            try:
                metadata["campaign_record"] = self._campaign_record()
            except Exception as exc:  # noqa: BLE001 — bookkeeping must never lose the eval row
                self.log.warning("campaign record failed: %s", exc)
        if self.cfg.gate_basis == "task_mean":
            result = dataclasses.replace(result, score=self._task_mean_eval_score(result, metadata))
        return tree.upsert_node_eval(
            self.conn,
            campaign=self.cfg.campaign,
            node_id=node_id,
            eval_kind=eval_kind,
            subset_label=self.cfg.subset_label,
            task_names=list(result.task_names),
            n_trials=result.n_trials,
            n_errors=result.n_errors,
            score=result.score,
            job_log_path=str(result.job_dir),
            solved_tasks=child_solved,
            unsolved_tasks=child_unsolved,
            partially_solved_tasks=child_partial,
            task_rewards=dict(result.task_rewards),
            improved_tasks=improved_tasks,
            regressed_tasks=regressed_tasks,
            source_pipeline_id=self.pipeline_id,
            metadata=metadata,
        )

    def _record_experiences_from_eval(
        self,
        *,
        node: tree.Node,
        node_eval: tree.NodeEval,
        parent_eval: tree.NodeEval | None,
        worker_kind: str,
    ) -> None:
        if parent_eval is None:
            return
        affected = [
            ("improved", task)
            for task in node_eval.improved_tasks
        ] + [
            ("regressed", task)
            for task in node_eval.regressed_tasks
        ]
        if not affected:
            return
        commit_sha = node.commit_sha
        commits = node.commits
        commit_number = (
            commits.index(commit_sha) + 1
            if commit_sha and commit_sha in commits else None
        )
        for kind, task in affected:
            try:
                tree.insert_task_experience(
                    self.conn,
                    campaign=self.cfg.campaign,
                    task=task,
                    node_id=node.id,
                    pipeline_id=self.pipeline_id,
                    worker_kind=worker_kind,
                    commit_sha=commit_sha,
                    commit_number=commit_number,
                    experience_kind=kind,
                    eval_kind=node_eval.eval_kind,
                    before_reward=parent_eval.task_rewards.get(task),
                    after_reward=node_eval.task_rewards.get(task),
                    analysis=(
                        f"{kind} on {node_eval.eval_kind}; summary may need "
                        "manual confirmation against original trajectories."
                    ),
                    code_change_summary=(
                        "Automatically inferred from task reward delta after "
                        f"{worker_kind} evaluation."
                    ),
                    artifact_paths=[p for p in [node_eval.job_log_path] if p],
                    confidence=0.55 if node_eval.eval_kind == "subset_final" else 0.8,
                    metadata={"source": "orchestrator_eval_delta"},
                )
            except Exception:
                self.log.warning("could not record task experience for %s", task, exc_info=True)

    def _record_nonpromote_experiences(
        self, *, kind: str, summary: str, worker_kind: str,
    ) -> None:
        """Record a NON-promoted node's claimed-task patterns as collective
        knowledge (kind='rejected' for a regression/no-gain, 'poisoned' for a
        verifier-gaming cheat). Realizes 'never drop the lesson': a non-promoted
        edit still teaches future proposers what to avoid. Best-effort; never
        raises into the loop."""
        if not _collective_knowledge_on() and not _knowledge_gate_on():
            # Knowledge channels are off; nothing consumes these rows. Skip the
            # writes to keep the legacy path byte-identical.
            return
        try:
            node = self.child_node
            commit_sha = getattr(node, "commit_sha", None)
            for task in (self.claimed_tasks or []):
                try:
                    tree.insert_task_experience(
                        self.conn,
                        campaign=self.cfg.campaign,
                        task=task,
                        node_id=getattr(node, "id", None),
                        pipeline_id=self.pipeline_id,
                        worker_kind=worker_kind,
                        commit_sha=commit_sha,
                        experience_kind=kind,
                        analysis=summary,
                        code_change_summary=(self._child_diff_summary() or "")[:500],
                        confidence=0.6,
                        metadata={"source": "nonpromote", "decision": kind},
                    )
                except Exception:
                    self.log.debug("nonpromote experience skip for %s", task, exc_info=True)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("nonpromote experience recording skipped: %s", exc)

    # ─── Entry point ──────────────────────────────────────────────────

    def run(self) -> int:
        """Execute the full pipeline. Returns shell-style exit code."""
        rc = 1
        try:
            self._register_pipeline()
            self._phase1_prepare()
            if self._preflight_no_work:
                # Sibling pipelines already hold every claim for this
                # parent's failing-task pool. We deliberately skipped
                # worktree creation in Phase 1 and have no child node;
                # finish the pipeline row cleanly and return success so
                # the supervisor's aggregate rc isn't poisoned by a
                # symptom of healthy parallel contention.
                tree.update_pipeline(
                    self.conn, self.pipeline_id,
                    status="no_change", finished_at=tree.utcnow_iso(),
                )
                return 0
            self._phase2_baseline()
            if self.cfg.bootstrap_only:
                # Supervisor-driven bootstrap precursor: stop after baseline so
                # parallel workers can fan out from a scored parent.
                self.log.info(
                    "bootstrap-only mode: parent %s scored, exiting before Phase 3",
                    self.parent_node.id if self.parent_node else "?",
                )
                tree.update_pipeline(
                    self.conn, self.pipeline_id,
                    status="done", finished_at=tree.utcnow_iso(),
                )
                rc = 0
            else:
                self._phase3_loop()
                self._phase4_pick_best_commit()
                rc = self._finalize()
            return rc
        except Exception as e:
            self.log.exception("pipeline failed: %s", e)
            self._mark_failed(str(e))
            return 1
        finally:
            # Honor --cleanup-worktree on every successful exit path
            # (including bootstrap-only and no_change). The worktree is only
            # useful for cursor-agent debugging when an iteration kept commits;
            # for everything else we save disk by removing it.
            try:
                if self.cfg.cleanup_worktree and self.worktree is not None:
                    self._cleanup_worktree()
            except Exception:
                self.log.warning("worktree cleanup failed (non-fatal)", exc_info=True)
            try:
                tree.release_claims(self.conn, pipeline_id=self.pipeline_id)
            except Exception:
                pass
            self.conn.close()

    # ─── Pipeline row ─────────────────────────────────────────────────

    def _register_pipeline(self) -> None:
        tree.insert_pipeline(
            self.conn,
            id=self.pipeline_id,
            campaign=self.cfg.campaign,
            parent_node_id=None,           # filled in after parent selection
            log_path=str(self.run_log_path),
            worktree_path=None,            # filled in after worktree creation
            pid=os.getpid(),
        )
        tree.heartbeat(self.conn, self.pipeline_id)
        self.log.info(
            "pipeline %s started (campaign=%s subset=%s parallel-friendly)",
            self.pipeline_id, self.cfg.campaign, self.cfg.subset_label,
        )

    def _mark_failed(self, msg: str) -> None:
        try:
            tree.update_pipeline(
                self.conn, self.pipeline_id,
                status="failed", finished_at=tree.utcnow_iso(),
            )
            if self.child_node:
                node = tree.get_node(self.conn, self.child_node.id)
                if node and node.status == "in_progress":
                    tree.update_node(self.conn, self.child_node.id, status="failed")
        except Exception:
            pass
        try:                    # R68(4): close this pipeline's open iteration row too
            with tree.transaction(self.conn):
                self.conn.execute(
                    "UPDATE iteration_outcomes SET outcome = 'failed', reason = ? "
                    "WHERE pipeline_id = ? AND outcome = 'running'",
                    (f"pipeline failed: {msg}"[:500], self.pipeline_id))
        except Exception:  # noqa: BLE001, S110 — best effort, like the node update above
            pass
        self.log.error("pipeline %s marked failed: %s", self.pipeline_id, msg)

    # ─── Phase 1: Preparation ─────────────────────────────────────────

    def _phase1_prepare(self) -> None:
        tree.update_pipeline(self.conn, self.pipeline_id, status="preparing")
        tree.heartbeat(self.conn, self.pipeline_id)
        # Before asking what work is left, hand back the work that dead siblings
        # are still holding. Claims outlive the process that took them, so without
        # this a killed pipeline subtracts its tasks from the pool permanently and
        # a restarted campaign preflights straight into "nothing unclaimed".
        for dead_id, n in tree.reap_dead_pipelines(self.conn, campaign=self.cfg.campaign):
            self.log.info("reaped dead pipeline %s: released %d claim(s)", dead_id, n)
        self._maybe_bootstrap_root()
        self._select_parent()
        if self.cfg.bootstrap_only:
            # Supervisor-driven baseline scoring only — no worktree, no
            # child node. Phase 2 will write the score directly onto the
            # parent (the just-bootstrapped root) and we exit immediately
            # after, so all subsequent workers can fan out from the
            # already-scored parent.
            return
        # Supervisor pre-claim short-circuit: if the parent supervisor
        # already claimed failing tasks under our `pipeline_id`, skip the
        # "is there work left?" preflight — by construction there IS work
        # (the supervisor would not have spawned us otherwise). Worktree
        # creation proceeds.
        has_pre_claims = bool(
            tree.list_active_claims(self.conn, pipeline_id=self.pipeline_id)
        )
        # Cheap preflight before the expensive `worktree.add` (~1-2 min of
        # `git worktree add` + `uv sync`). If the parent is already scored
        # AND every one of its failing tasks is already held by a sibling
        # claim, this worker can't possibly do useful work — short-circuit
        # now and exit `no_change` instead of paying setup costs only to
        # discover the empty-claim path in Phase 3.
        if not has_pre_claims and self._preflight_pool_is_empty():
            self.log.info(
                "preflight: parent %s has no unclaimed failing tasks left "
                "for subset=%s (every candidate is already held by a "
                "sibling pipeline). Skipping worktree creation; this "
                "pipeline will exit no_change.",
                self.parent_node.id if self.parent_node else "?",
                self.cfg.subset_label,
            )
            self._preflight_no_work = True
            return
        self._create_worktree()
        self._create_child_node()

    def _preflight_pool_is_empty(self) -> bool:
        """Read-only check: would Phase 3's `pick_and_claim` come up empty?

        Returns False (i.e. "don't short-circuit") in any case where the
        check would be unreliable:
          - the campaign has no scored eligible node yet — Phase 2 will
            score the parent and populate `failed_tasks`; we can't know
            the pool here.
          - `--baseline-logs` was provided — the failing tasks aren't in
            the DB yet; Phase 2 parses them out shortly. Letting the
            normal flow run preserves the existing semantics.

        Otherwise consults `pool.unresolved_tasks` and returns True only
        when it comes back empty.
        """
        if self.cfg.baseline_logs is not None:
            return False
        if self.cfg.pipeline_kind == "regression_resolve":
            if not self.parent_node or not self.parent_node.regressed_tasks:
                return True
            active = {
                c.failure_task for c in tree.list_active_claims(
                    self.conn,
                    campaign=self.cfg.campaign,
                    subset=self.cfg.subset_label,
                    claim_kind="regression_resolve",
                    parent_id=self.parent_node.id,
                )
            }
            subset_filter = set(self.cfg.subset_tasks or [])
            candidates = [
                t for t in self.parent_node.regressed_tasks
                if (not subset_filter or t in subset_filter) and t not in active
            ]
            return not candidates
        # If no node has scored yet, `pool.best_node` returns None and the
        # pool comes back empty for the wrong reason. Don't short-circuit
        # — Phase 2 may still produce useful failing tasks.
        if pool.best_node(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
        ) is None:
            return False
        subset_filter = self.cfg.subset_tasks or None
        remaining = pool.unresolved_tasks(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
            subset_filter=subset_filter,
        )
        return not remaining

    def _existing_root_id(self) -> str | None:
        """Read-only existence check for `(campaign, subset)`'s root.

        Returns the root id if one exists, else None. Used by
        `_maybe_bootstrap_root` to short-circuit the seed-commit
        resolution (notably the `git fetch origin develop` round-trip)
        when this campaign has already been bootstrapped. The
        IMMEDIATE-transaction check inside `bootstrap_root_if_absent`
        remains the authoritative race protection.
        """
        row = self.conn.execute(
            "SELECT id FROM nodes WHERE campaign = ? AND subset = ? "
            "AND parent_id IS NULL ORDER BY created_at ASC LIMIT 1",
            (self.cfg.campaign, self.cfg.subset_label),
        ).fetchone()
        return row["id"] if row else None

    def _unscored_orphan_root_id(self) -> str | None:
        """This campaign's root, if it exists and nothing in the tree is scored.

        The recovery path for a campaign whose first attempt bootstrapped a root
        and then died — a crash between bootstrap and Phase 2 leaves a tree that
        every later attempt refuses to start from. See `_select_parent`.

        Deliberately narrow: it returns None as soon as any node carries a score,
        so it can only ever rescue a campaign that never got off the ground, and
        cannot quietly reset a running campaign to its root.
        """
        scored = self.conn.execute(
            "SELECT 1 FROM nodes WHERE campaign = ? AND subset = ? "
            "AND score IS NOT NULL LIMIT 1",
            (self.cfg.campaign, self.cfg.subset_label),
        ).fetchone()
        if scored:
            return None
        return self._existing_root_id()

    def _should_seed_from_develop(self) -> bool:
        """Return True if the bootstrap root should be seeded from
        `origin/develop` rather than from a user-supplied source.

        Policy: only "default greenfield" runs (no explicit baseline) get
        the develop-tip treatment. `--baseline-logs` short-circuits the
        develop fetch because the user has already named a job-run source.
        """
        if self.cfg.baseline_logs is not None:
            return False
        return True

    def _maybe_bootstrap_root(self) -> None:
        """Atomically ensure exactly one root exists for (campaign, subset).

        Safe under N parallel workers — `tree.bootstrap_root_if_absent` does
        the check-and-insert inside a single IMMEDIATE transaction so only
        one worker ever inserts.

        Seed-commit policy
        ~~~~~~~~~~~~~~~~~~
        - Default (no `--baseline-logs`): seed from `origin/develop` of
          the `monet_code` submodule. Fetches it fresh so a fresh campaign
          is reproducible regardless of whatever the developer happens to
          have checked out locally (e.g. a feature branch or a stale
          `develop`). This is the path the supervisor's bootstrap precursor
          takes.
        - With `--baseline-logs`: seed from `monet_code` HEAD on disk.
          The user has already produced a baseline against some
          specific commit; we trust their checkout to match.

        Performance note: we do a cheap read-only existence check
        BEFORE resolving the seed commit. `monet_develop_tip()` does
        a `git fetch origin develop` (~hundreds of ms to seconds) and
        every worker that joins an already-bootstrapped campaign
        would otherwise pay that cost for nothing. The transactional
        check inside `bootstrap_root_if_absent` remains the
        authoritative race protection — this read is just a fast
        path.
        """
        existing_id = self._existing_root_id()
        if existing_id is not None:
            # Fast path: someone (us in a previous run, or a sibling
            # worker) already bootstrapped this campaign+subset. Skip
            # the seed-commit resolution entirely (no `git fetch`) —
            # the existing row's commit/branch is what matters.
            self.log.info(
                "root for subset=%s already exists: %s",
                self.cfg.subset_label, existing_id,
            )
            self._backfill_root_works_md_if_missing(existing_id)
            return

        # Slow path: this is the first worker to see an empty tree
        # for this campaign+subset. Resolve the seed commit per policy.
        if self._should_seed_from_develop():
            seed_ref = os.environ.get("DARWINX_EVOLVE_ROOT_COMMIT", "").strip()
            if seed_ref:
                # Evolve on top of an explicit agent build (e.g. a PR head)
                # instead of origin/develop, while still running a fresh
                # baseline. The companion DARWINX_EVOLVE_ROOT_FETCH_REF names a
                # branch to fetch so a remote-only sha becomes resolvable.
                # See docs/self_evolve/CLUSTER_LAUNCH.md.
                fetch_ref = os.environ.get(
                    "DARWINX_EVOLVE_ROOT_FETCH_REF", "",
                ).strip() or None
                commit, branch = worktree.resolve_seed_commit(
                    seed_ref, fetch_ref=fetch_ref,
                )
                self.log.info(
                    "seeding root from DARWINX_EVOLVE_ROOT_COMMIT=%s -> %s "
                    "(label=%s)",
                    seed_ref, worktree.short_sha(commit), branch,
                )
            else:
                commit, branch = worktree.monet_develop_tip()
                self.log.info(
                    "seeding root from origin/develop tip: %s "
                    "(no --baseline-logs given)",
                    worktree.short_sha(commit),
                )
        else:
            commit = worktree.current_monet_commit()
            branch = worktree.current_monet_branch()
        root_id, created_now = tree.bootstrap_root_if_absent(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
            branch_name=branch,
            commit_sha=commit,
            pipeline_id=self.pipeline_id,
        )
        if created_now:
            self.log.info(
                "no nodes yet for subset=%s; bootstrapped root %s from %s",
                self.cfg.subset_label, root_id, branch,
            )
            # Remember we own the bootstrap so we can fall back to it in
            # _select_parent and so Phase 2 knows to score it.
            self._bootstrapped_root_id: str | None = root_id
            # Write a placeholder works.md so the visualizer shows useful
            # context for the root (commit, branch, pending baseline) even
            # before Phase 2 finishes. _phase2_baseline overwrites this with
            # the final score + failing tasks once scoring completes.
            self._write_root_works_md(tree.get_node(self.conn, root_id), pending=True)
        else:
            # Lost the race — a sibling worker inserted between our
            # pre-check and the IMMEDIATE-transaction insert. Same
            # follow-up as the fast path (idempotent works.md backfill).
            self.log.info(
                "root for subset=%s appeared mid-bootstrap: %s (lost race to sibling)",
                self.cfg.subset_label, root_id,
            )
            # Best-effort backfill for legacy campaigns whose roots were
            # bootstrapped before this code path wrote works.md. Idempotent:
            # if the file already exists with the right path recorded, we
            # rewrite it from the latest DB state (cheap, ~1KB).
            self._backfill_root_works_md_if_missing(root_id)

    def _select_parent(self) -> None:
        # Supervisor handoff: if the parent was pre-claimed for us
        # (`--_parent-id <id>`), look it up directly and skip the
        # strategy. This is what stops two siblings spawned in the
        # same instant from racing on the strategy's tiebreak hash and
        # landing on the same parent (which would in turn race on the
        # claim table). Standalone runs (no override) fall through to
        # the configured strategy.
        if self.cfg.parent_id_override is not None:
            n = tree.get_node(self.conn, self.cfg.parent_id_override)
            if n is None:
                raise RuntimeError(
                    f"--_parent-id {self.cfg.parent_id_override!r} not found "
                    f"in tree (supervisor handoff is broken or stale)"
                )
            self.parent_node = n
            self.log.info(
                "parent: %s (branch=%s commit=%s score=%s subset=%s) "
                "[supervisor pre-claim]",
                n.id, n.branch_name, worktree.short_sha(n.commit_sha or "?"),
                n.score, n.subset,
            )
            tree.update_pipeline(
                self.conn, self.pipeline_id, parent_node_id=self.parent_node.id,
            )
            return

        try:
            strategy = parent_selection.get_strategy(self.cfg.parent_strategy)
            self.parent_node = strategy.select(
                self.conn,
                campaign=self.cfg.campaign,
                subset=self.cfg.subset_label,
                pipeline_id=self.pipeline_id,
            )
            self.log.info(
                "parent: %s (branch=%s commit=%s score=%s subset=%s)",
                self.parent_node.id, self.parent_node.branch_name,
                worktree.short_sha(self.parent_node.commit_sha or "?"),
                self.parent_node.score, self.parent_node.subset,
            )
            tree.update_pipeline(
                self.conn, self.pipeline_id, parent_node_id=self.parent_node.id,
            )
        except parent_selection.NoEligibleParentError:
            # Fall back to the bootstrapped root we just created if any.
            root_id = getattr(self, "_bootstrapped_root_id", None)
            if not root_id and (self.cfg.bootstrap_only or self.cfg.baseline_logs):
                # Bootstrap precursors are allowed to select an unscored root:
                # Phase 2 immediately scores it from the provided baseline logs
                # (or by running the baseline). This also handles the narrow
                # race where bootstrap_root_if_absent reports "lost race" to a
                # just-created root before any scored parent is eligible.
                root_id = self._existing_root_id()
            if not root_id:
                # An orphaned root: bootstrapped by an earlier attempt that died
                # before Phase 2 could score it. Without this the campaign is
                # wedged permanently — bootstrap is idempotent, so every retry
                # sees "root already exists", never sets _bootstrapped_root_id,
                # and raises here again. Recovery needed a hand-edited database,
                # which is not a thing an unattended multi-day run can wait for.
                #
                # Adopting it is safe precisely because nothing is scored yet:
                # there is no other node the strategy could have preferred, and
                # Phase 2 does to it exactly what it would have done on the
                # first attempt. The condition stops applying the moment any
                # node has a score, so a genuine "no eligible parent" later in
                # a campaign — which means something else is wrong — still
                # raises.
                root_id = self._unscored_orphan_root_id()
                if root_id:
                    self.log.warning(
                        "adopting orphaned root %s: it was bootstrapped by an "
                        "earlier attempt that died before scoring it",
                        root_id,
                    )
            if not root_id:
                raise
            n = tree.get_node(self.conn, root_id)
            assert n
            self.parent_node = n
            tree.update_pipeline(
                self.conn, self.pipeline_id, parent_node_id=self.parent_node.id,
            )
            self.log.info(
                "no eligible scored parent yet — using bootstrapped root %s "
                "(will score it in Phase 2)", n.id,
            )

    def _create_worktree(self) -> None:
        assert self.parent_node and self.parent_node.commit_sha
        self.worktree = worktree.add_eval_worktree(
            pipeline_id=self.pipeline_id,
            parent_commit=self.parent_node.commit_sha,
            repo_root=self.cfg.repo_root,
        )
        tree.update_pipeline(
            self.conn, self.pipeline_id, worktree_path=str(self.worktree.eval_dir),
        )
        self.log.info(
            "worktree: %s (branch=%s)", self.worktree.eval_dir, self.worktree.monet_branch,
        )

    def _create_child_node(self) -> None:
        assert self.parent_node and self.worktree
        child_id = tree.new_id()
        # `commit_sha` starts at the parent's HEAD (the branch base); each
        # kept iteration advances it via `tree.append_commits`. `commits=[]`
        # at insert time — children don't claim the parent's commit as
        # "theirs"; only commits added by this node's iterations are recorded.
        tree.insert_node(
            self.conn,
            id=child_id,
            campaign=self.cfg.campaign,
            branch_name=self.worktree.monet_branch,
            commit_sha=self.parent_node.commit_sha,
            commits=[],
            parent_id=self.parent_node.id,
            subset=self.cfg.subset_label,
            status="in_progress",
            pipeline_id=self.pipeline_id,
        )
        tree.insert_node_edge(
            self.conn,
            campaign=self.cfg.campaign,
            parent_id=self.parent_node.id,
            child_id=child_id,
            edge_type=(
                "regression_resolve"
                if self.cfg.pipeline_kind == "regression_resolve"
                else "evolve"
            ),
            parent_role=(
                "regression_target"
                if self.cfg.pipeline_kind == "regression_resolve"
                else "evolve"
            ),
            pipeline_id=self.pipeline_id,
        )
        tree.update_pipeline(self.conn, self.pipeline_id, child_node_id=child_id)
        # Initialize per-node markdown stubs so the visualizer shows something
        # even mid-run.
        node_dir = tree.node_dir(self.cfg.reports_root, self.cfg.campaign, child_id)
        node_dir.mkdir(parents=True, exist_ok=True)
        (node_dir / "works.md").write_text(
            f"# {self.cfg.pipeline_kind} node `{child_id}`\n\n"
            f"- branch: `{self.worktree.monet_branch}`\n"
            f"- parent: `{self.parent_node.id}`\n\n"
            f"_pipeline {self.pipeline_id} in progress…_\n"
        )
        (node_dir / "effort.md").write_text(
            f"# Self-evolving effort: {self.worktree.monet_branch}\n\n"
            f"Pipeline `{self.pipeline_id}` started at {tree.utcnow_iso()}.\n\n"
        )
        tree.update_node(
            self.conn, child_id,
            works_md_path=str(node_dir / "works.md"),
            effort_md_path=str(node_dir / "effort.md"),
        )
        # Refresh AFTER the path columns are populated so callers (notably
        # _effort_append in Phase 3) see the real effort.md path rather than
        # the NULL from the bare insert.
        self.child_node = tree.get_node(self.conn, child_id)
        self.log.info("child node: %s", child_id)

    # ─── Phase 2: Baseline ────────────────────────────────────────────

    def _phase2_baseline(self) -> None:
        assert self.parent_node
        tree.update_pipeline(self.conn, self.pipeline_id, status="baseline")
        tree.heartbeat(self.conn, self.pipeline_id)

        # If parent already has a search eval for our subset, we're done.
        parent_search_eval = self._search_eval(self.parent_node)
        if parent_search_eval is not None:
            self.log.info(
                "parent %s already scored (%.4f) on subset=%s — skipping baseline",
                self.parent_node.id, parent_search_eval.score, parent_search_eval.subset_label,
            )
            self._populate_passing_pool()
            return

        # Need to score the parent. Either parse existing logs or run.
        adaptive_mode = (
            self.cfg.adaptive_subset_enabled and self.cfg.subset_label == "full"
        )
        if self.cfg.baseline_from and self.parent_node.parent_id is None and not adaptive_mode:
            result = self._baseline_from_result(self.cfg.baseline_from)          # R30
        elif self.cfg.baseline_logs:
            self.log.info("using --baseline-logs %s as parent score", self.cfg.baseline_logs)
            result = eval_runner.parse_existing_result_dir(self.cfg.baseline_logs)
            # If the user provided a full-benchmark baseline but is running on
            # a smaller subset (e.g. smoke-10), recompute the score over just
            # the subset's tasks — the full mean isn't apples-to-apples.
            if (
                not adaptive_mode
                and self.cfg.subset_label != "full"
                and self.cfg.subset_tasks
            ):
                result = eval_runner.restrict_to_subset(
                    result,
                    subset_label=self.cfg.subset_label,
                    task_names=self.cfg.subset_tasks,
                )
                self.log.info(
                    "restricted baseline to subset=%s: %d tasks → score %.4f",
                    self.cfg.subset_label,
                    len(self.cfg.subset_tasks), result.score,
                )
        else:
            # Bootstrap-only mode skips worktree creation, so we run the
            # baseline harbor eval in the main repo. Harbor only reads
            # monet_code/ — it doesn't mutate it — so this is safe even with
            # the user's clone in active use.
            cwd = self.worktree.eval_dir if self.worktree else self.cfg.repo_root
            # Lift n_concurrent for the bootstrap precursor only. This is the
            # blocking baseline that gates a parallel campaign, so the wall-
            # clock win is felt by every subsequent worker. Read
            # `harbor.n_concurrent_bootstrap` from the YAML and pass it via the
            # env override that run_harbor.py honors. Mini-evals (Phase 3) and
            # final evals are unaffected.
            extra_env: dict[str, str] | None = None
            if self.cfg.bootstrap_only:
                bootstrap_nc = _bootstrap_n_concurrent(self.cfg.config_path)
                if bootstrap_nc is not None:
                    self.log.info(
                        "bootstrap precursor: lifting harbor n_concurrent to %d "
                        "for one-time baseline (mini-evals keep the default)",
                        bootstrap_nc,
                    )
                    extra_env = {"DARWINX_EVAL_HARBOR_N_CONCURRENT": str(bootstrap_nc)}
            baseline_tasks = [] if adaptive_mode else self.cfg.subset_tasks
            self.log.info("running baseline eval on subset=%s in %s", self.cfg.subset_label, cwd)
            with self._heartbeat_during_eval("baseline eval"):
                result = self._run_full(
                    config_path=self.cfg.config_path,
                    cwd=cwd,
                    subset=self.cfg.subset_label,
                    task_names=baseline_tasks,
                    job_name=f"baseline_{self.pipeline_id}",
                    extra_env=extra_env,
                    tee_log_path=getattr(self, "run_log_path", None),
                )

        if adaptive_mode and self.parent_node.parent_id is None:
            root_full = self._persist_node_eval_result(
                node_id=self.parent_node.id,
                eval_kind="root_full",
                result=result,
                metadata={"basis": "root_full"},
            )
            subset = self._adaptive_subset_for_root(result, root_node_id=self.parent_node.id)
            subset_result = eval_runner.restrict_to_subset(
                result,
                subset_label=self.cfg.subset_label,
                task_names=subset.tasks,
            )
            self._persist_node_eval_result(
                node_id=self.parent_node.id,
                eval_kind="subset_final",
                result=subset_result,
                metadata={
                    "basis": "adaptive_root_projection",
                    "root_full_eval_id": root_full.id,
                    "adaptive_label": subset.label,
                    "partially_solved_tasks": subset.partially_solved_tasks,
                    "unsolved_tasks": subset.unsolved_tasks,
                    "canary_tasks": subset.canary_tasks,
                },
            )
            result_for_pool = subset_result
        else:
            self._persist_node_eval_result(
                node_id=self.parent_node.id,
                eval_kind="subset_final",
                result=result,
                metadata={"basis": "baseline_from" if getattr(result, "baseline_from", None)
                          else "baseline_subset"},
            )
            result_for_pool = result

        # Promote the parent/root metadata; eval details live in node_evals.
        # Also persist the scalar score onto the node row: the bootstrap/root
        # path previously left nodes.score NULL (only node_evals was written),
        # which made the merge selector report "no scored root" and skip merges
        # entirely (the root is the floor every merge candidate is compared
        # against). Use the same subset_final score search_eval_by_node reads, so
        # nodes.score and the eval agree.
        root_score = result_for_pool.score
        if self.cfg.gate_basis == "task_mean":
            # R37(2): the same R29 mean _persist_node_eval_result stored on the subset_final
            # row (a no_change child copies parent_node.score, so it must be the mean too).
            mean_score, _means = _mean_node_score(result_for_pool, self.hooks.sample_scores)
            if mean_score is not None:
                root_score = mean_score
        tree.update_node(
            self.conn,
            self.parent_node.id,
            status="completed",
            score=root_score,
        )
        self.parent_node = tree.get_node(self.conn, self.parent_node.id)
        self.log.info(
            "parent score: %.4f (%d failing tasks recorded)",
            root_score, len(result_for_pool.failed_task_names),
        )
        if self.cfg.lineage_history:
            self._stamp_campaign_record()
        # If this parent is a root (parent_id IS NULL), refresh its works.md
        # with the final baseline summary now that we have a real score +
        # failing-tasks list. Non-root parents have iteration-driven
        # works.md written by _create_child_node and aren't touched here.
        if self.parent_node.parent_id is None:
            self._write_root_works_md(self.parent_node, pending=False)
        if self.cfg.infra_abort_rate is not None:
            self._abort_if_infra_rate(result_for_pool)
        if self._hook_on("after_eval"):
            self._after_eval("adjudicated")
        self._populate_passing_pool(result=result_for_pool)

    def _baseline_from_result(self, jobs) -> eval_runner.EvalResult:
        """R30: the root's baseline eval from a stored k-sample job; nothing is run.

        Checked again here (commit, task set, k, infra; the launcher also checked the
        protocol). Raises BaselineFromError on any mismatch.
        """
        from beagle.algorithms.darwinx import baseline_from as bf
        tasks = [str(t) for t in (self.cfg.subset_tasks or [])]
        k = max(1, int(getattr(self.cfg, "mini_eval_k_samples", 1) or 1))
        repo = str(self.worktree.monet_dir) if self.__dict__.get("worktree") else \
            str(getattr(self.cfg, "repo_root", "") or "") or None       # R56: bookkeeping parent
        for line in bf.check(jobs, root_sha=self.parent_node.commit_sha or "", tasks=tasks, k=k,
                             repo=repo, hooks=self.hooks,
                             bookkeeping=self._lineage_files().is_bookkeeping):
            self.log.info("%s", line)
        if bf.is_multi(jobs):
            # R43: one job_log_path for the root's eval row: the panel's samples, linked.
            job = str(bf.combined_job(jobs, tasks, Path(self.campaign_dir) / "baseline_from_job",
                                      self.hooks))
            self.log.info("baseline_from: combined %d jobs into %s", len(jobs), job)
        else:
            job = str(jobs)
        result = eval_runner._build_eval_result(
            bf.eval_raw(job, tasks=tasks, k=k, hooks=self.hooks), Path(job),
            subset=f"full@avg{k}", task_names=tasks,
        )
        result.baseline_from = job
        self.log.info("root %s scored from baseline_from %s; no baseline job started",
                      self.parent_node.id, job)
        return result

    def _infra_sample_rows(self, result) -> list[dict]:
        """Sample rows from the on-disk run.json, before absorption collapses them.

        ``result.raw`` is the post-absorption aggregate (one row per task, INFRA
        trials already removed). The gate has to see the trials that were run.
        """
        job = getattr(result, "job_dir", None)
        if job:
            path = Path(job) / "run.json"
            if path.is_file():
                try:
                    raw = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    raw = {}
                rows = raw.get("per_task_results") if isinstance(raw, dict) else None
                if rows:
                    return list(rows)
            # R48: a job without per-sample run.json rows (a baseline_from list's combined dir,
            # an evaluate run dir): one row per sample, INFRA when the benchmark voids it.
            samples = self._sample_dir_rows(Path(job))
            if samples:
                return samples
        return list((getattr(result, "raw", None) or {}).get("per_task_results") or [])

    def _sample_dir_rows(self, job: Path) -> list[dict]:
        """R48: one row per sample of ``job`` (``hooks.sample_scores(samples=True)``): an
        ``INFRA:`` row for a void sample, else its score. [] when the hook reads nothing."""
        try:
            got = self.hooks.sample_scores(job, samples=True) or {}
        except Exception as exc:  # noqa: BLE001 — no rows: the caller falls back
            self.log.warning("sample_scores(%s) failed: %s", job, exc)
            return []
        rows: list[dict] = []
        for task, samples in got.items():
            for s in samples or []:
                if not isinstance(s, dict):
                    continue
                name = str(s.get("sample") or task)
                if s.get("void"):
                    rows.append({"task_id": name, "reward": None, "error": f"INFRA: {s['void']}"})
                elif s.get("score") is None:
                    rows.append({"task_id": name, "reward": None, "error": "INFRA: no score"})
                else:
                    rows.append({"task_id": name, "reward": float(s["score"]), "error": None})
        return rows

    def _abort_if_infra_rate(self, result) -> None:
        """``infra_abort_rate``: stop before propose when more than that share of the baseline
        samples are INFRA. Called only when the field is set."""
        limit = float(self.cfg.infra_abort_rate)
        rows = self._infra_sample_rows(result)
        if not rows:
            return
        infra: list[tuple[str, str]] = []
        for row in rows:
            err = str(row.get("error") or "").strip()
            if err.startswith("INFRA") or (row.get("reward") is None and err):
                infra.append((str(row.get("task_id") or "?"), err[:400]))
        ratio = len(infra) / len(rows)
        self.log.info(
            "baseline INFRA rate %.0f%% (%d/%d samples), abort above %.0f%%",
            100 * ratio, len(infra), len(rows), 100 * limit,
        )
        if ratio <= limit:
            return
        reason = f"INFRA rate {100 * ratio:.0f}%"
        body = "\n".join([reason] + [f"- {tid}: {err}" for tid, err in infra]) + "\n"
        for node in (self.__dict__.get("child_node"), self.parent_node):
            if node is None:
                continue
            path = getattr(node, "effort_md_path", None) or getattr(node, "works_md_path", None)
            if not path:
                continue
            with open(path, "a", encoding="utf-8") as handle:
                handle.write("\n" + body)
            tree.update_node(self.conn, node.id, status="failed")
        raise RuntimeError(reason)

    def _populate_passing_pool(self, result: eval_runner.EvalResult | None = None) -> None:
        """Fill self.passing_for_canary (Layer-3 canary picker) = parent solves
        UNION root full-eval solves, so a root-solved task can't silently regress
        unprobed. Gated by DARWINX_GATE_FULL_SOLVED_PRESERVATION. (legitimacy audit 2026-07-02)"""
        base: list[str] = []
        if result is not None:
            base = list(result.solved_tasks)
        else:
            assert self.parent_node
            parent_eval = self._search_eval(self.parent_node)
            if parent_eval is not None:
                base = list(parent_eval.solved_tasks)
            elif self.parent_node.job_log_path:
                try:
                    r = eval_runner.parse_existing_result_dir(Path(self.parent_node.job_log_path))
                    base = list(r.solved_tasks)
                except Exception:
                    base = []
        enabled = os.environ.get(
            "DARWINX_GATE_FULL_SOLVED_PRESERVATION", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}
        root_solved: list[str] = []
        if enabled:
            try:
                root_eval = tree.root_full_eval(self.conn, campaign=self.cfg.campaign)
                root_solved = list(getattr(root_eval, "solved_tasks", None) or [])
            except Exception as e:  # noqa: BLE001
                self.log.warning("passing pool: root_full_eval failed (%s)", e)
        self.passing_for_canary = _union_solved_pools(base, root_solved, enabled=enabled)

    # ─── Phase 3: Self-evolve loop ────────────────────────────────────

    def _sort_by_repair_value(self, tasks: list[str]) -> list[str]:
        """Return `tasks` sorted descending by `_task_repair_value`.

        Used by the resolver path so the prompt's "Regressions to investigate"
        block lists the highest-impact regressions first. Repair value is a
        function of historical resolver success / failure / fragility per
        `tree.task_outcome_stats`; tasks with no history score 1.0 (neutral).

        Stable: ties break alphabetically so the prompt is deterministic.
        """
        if not tasks:
            return []
        stats = tree.task_outcome_stats(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
        )
        return sorted(
            tasks,
            key=lambda t: (
                -regression_selection._task_repair_value(t, stats),
                t,
            ),
        )

    def _acquire_claimed_tasks(self) -> list[str]:
        """Return the failing tasks this pipeline should attempt to resolve.

        Two-path claim flow:
          - Supervisor-driven runs: the supervisor already pre-claimed our
            failing tasks atomically before spawning us. Read them straight
            off the claims table by `pipeline_id` and skip `pick_and_claim`
            (calling it would falsely treat our own pre-claims as "taken
            by someone else" and return []).
          - Standalone runs: no pre-claim exists, so claim from the
            campaign-wide shared pool.

        For `regression_resolve` pipelines, both paths return the claimed
        tasks sorted by repair value (highest first) so the prompt's
        "Regressions to investigate" listing is stable and prioritized.

        Factored out of `_phase3_loop` so unit tests can pin down both
        branches without standing up a full worktree / child node.
        """
        assert self.parent_node
        pre_claims = [
            c.failure_task for c in tree.list_active_claims(
                self.conn, pipeline_id=self.pipeline_id,
            )
        ]
        if pre_claims:
            if self.cfg.pipeline_kind == "regression_resolve":
                pre_claims = self._sort_by_repair_value(pre_claims)
            self.log.info(
                "using %d pre-claimed task(s) from supervisor: %s",
                len(pre_claims), pre_claims,
            )
            return pre_claims
        if self.cfg.pipeline_kind == "regression_resolve":
            candidates = list(self.parent_node.regressed_tasks)
            subset_filter = set(self.cfg.subset_tasks or [])
            if subset_filter:
                candidates = [t for t in candidates if t in subset_filter]
            # Sort candidates by repair value first so `try_claim_tasks`
            # iterates highest-priority tasks first when contending with
            # sibling resolvers.
            candidates = self._sort_by_repair_value(candidates)
            # Resolver claims the full regression set by default so a single
            # worker owns the parent's whole "what got broken" list. The
            # `--regression-max-claim` knob caps this for operators worried
            # about per-iteration mini-eval cost; 0 / None means no cap.
            max_claim = self.cfg.regression_max_claim
            k = (
                len(candidates)
                if not max_claim or max_claim <= 0
                else min(max_claim, len(candidates))
            )
            claimed = tree.try_claim_tasks(
                self.conn,
                campaign=self.cfg.campaign,
                subset=self.cfg.subset_label,
                candidate_tasks=candidates,
                k=k,
                pipeline_id=self.pipeline_id,
                parent_id=self.parent_node.id,
                claim_kind="regression_resolve",
            )
            # `try_claim_tasks` preserves input order, but re-sort defensively
            # in case a future refactor changes that contract.
            return self._sort_by_repair_value(claimed)
        if self.cfg.claim_active_failing_only:
            active = self._active_tasks()
            if active:
                # R70 (claim_active_failing_only): claimed = active tasks with >= 1 failing parent
                # sample, in config order; fewer than n_failure_tasks claims fewer. Never a canary or
                # any other non-active task.
                failing, passing = [], []
                for task in active:
                    scores = self._parent_ksample_scores(task)[0]
                    (failing if any(v <= 0.99 for v in scores) else passing).append(task)
                self.log.info("claim from active tasks only: failing %s; no failing parent sample %s",
                              failing or "-", passing or "-")
                return tree.try_claim_tasks(
                    self.conn, campaign=self.cfg.campaign, subset=self.cfg.subset_label,
                    candidate_tasks=failing, k=self.cfg.n_failure_tasks,
                    pipeline_id=self.pipeline_id, parent_id=self.parent_node.id)
        subset_filter = self.cfg.subset_tasks or None
        return pool.pick_and_claim(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
            subset_filter=subset_filter,
            k=self.cfg.n_failure_tasks,
            pipeline_id=self.pipeline_id,
            parent_id=self.parent_node.id,
        )

    def _active_tasks(self) -> list[str]:
        """R70: the active tasks (``benchmark.options.priority_tasks``, which the launcher passes
        as DARWINX_EVAL_PRIORITY_TASKS; matched as the claim pool matches them, in that order)
        of this run's subset, canaries left out. [] unless ``claim_active_failing_only``."""
        if not self.cfg.claim_active_failing_only:
            return []
        needles = pool._priority_substrings()
        subset = [str(t) for t in (self.cfg.subset_tasks or [])]
        canaries = {str(t) for t in (self.cfg.guard_canary_tasks or [])}
        out: list[str] = []
        for needle in needles:
            out += [t for t in subset if needle in t.lower() and t not in out and t not in canaries]
        return out

    def _unclaimed_active(self) -> list[str]:
        """R70: active tasks this pipeline did not claim; still in the mini-eval as no-drop rows
        (canary rows). [] unless ``claim_active_failing_only``."""
        claimed = set(self.claimed_tasks or [])
        return [t for t in self._active_tasks() if t not in claimed]

    def _phase3_loop(self) -> None:
        assert self.parent_node and self.child_node and self.worktree
        tree.update_pipeline(self.conn, self.pipeline_id, status="evolving")
        if self.cfg.gate_basis == "task_mean":
            self._ensure_parent_topup()

        self.claimed_tasks = self._acquire_claimed_tasks()
        if not self.claimed_tasks:
            self.log.warning(
                "no failing tasks available to claim under parent %s "
                "(possibly all already claimed by sibling pipelines)",
                self.parent_node.id,
            )
            tree.update_pipeline(
                self.conn, self.pipeline_id, selected_tasks_json=[]
            )
            return
        tree.update_pipeline(
            self.conn, self.pipeline_id,
            selected_tasks_json=self.claimed_tasks,
        )
        self.log.info("claimed tasks: %s", self.claimed_tasks)

        # Iteration loop.
        for i in range(1, self.cfg.max_loop_iters + 1):
            tree.heartbeat(self.conn, self.pipeline_id)
            tree.update_pipeline(self.conn, self.pipeline_id, current_iteration=i)
            self.log.info("=== iteration %d/%d ===", i, self.cfg.max_loop_iters)

            outcome = self._run_iteration(i)
            self.iterations.append(outcome)

            # Stop spending iterations on a proposer we cannot reach.
            #
            # WHY THIS EXISTS. A campaign burned iterations 5-12 on
            # `Error: fetch failed` -- its proposer's private proxy had been
            # killed -- and each one consumed an iteration, wrote a prompt
            # artifact, and logged nothing that distinguished it from a weak
            # proposal. The run finished "12 iterations, 0 candidates", which
            # reads as a search that found nothing rather than a loop shouting
            # into a dead socket. Retrying a network fault costs an iteration and
            # can never succeed until a human fixes the transport, so the honest
            # move is to stop and say so.
            if self._transport_failures >= _transport_abort_after():
                self.log.error(
                    "ABORTING the loop: %d consecutive iterations could not reach the "
                    "proposer's model. This is infrastructure, not the search -- check "
                    "the proposer's gateway URL and that a sanitizer is listening on it. "
                    "Remaining iterations would fail identically.",
                    self._transport_failures,
                )
                self._effort_append(
                    f"\n**loop aborted**: {self._transport_failures} consecutive "
                    f"proposer transport failures (see the analyze logs).\n"
                )
                break

            if outcome.both_targets_pass(self.claimed_tasks) and outcome.preservation_passed():
                self.log.info(
                    "iteration %d: claimed and preservation tasks pass — early exit", i,
                )
                break
            if (
                _qd_archive_on()
                and not outcome.reverted
                and outcome.both_targets_pass(self.claimed_tasks)
            ):
                # QD: claimed target(s) solved (even if preservation regressed) —
                # lock the specialist win; further mutation risks losing it.
                self.log.info(
                    "iteration %d: QD specialist win locked (claimed solved) — "
                    "stop mutating", i,
                )
                break

    def _persist_iteration_outcome(
        self,
        outcome: IterationOutcome,
        *,
        stage: str,
        outcome_name: str,
        reverted_shas: list[str] | None = None,
    ) -> None:
        if not self.child_node:
            return
        claimed_rewards = {
            t: float(outcome.rewards_per_task.get(t, 0.0))
            for t in self.claimed_tasks
        }
        canary_rewards = {
            t: float(outcome.rewards_per_task.get(t, 0.0))
            for t in outcome.canary_tasks
        }
        tree.upsert_iteration_outcome(
            self.conn,
            campaign=self.cfg.campaign,
            pipeline_id=self.pipeline_id,
            node_id=self.child_node.id,
            iteration=outcome.iteration,
            stage=stage,
            outcome=outcome_name,
            reason=outcome.reason,
            committed_shas=outcome.committed_shas,
            reverted=outcome.reverted,
            reverted_shas=reverted_shas or ([] if not outcome.reverted else outcome.committed_shas),
            mini_eval_job_path=(
                str(outcome.mini_eval_job_dir) if outcome.mini_eval_job_dir else None
            ),
            mini_eval_score=outcome.mini_eval_score,
            mini_eval_n_trials=outcome.mini_eval_n_trials,
            mini_eval_n_errors=outcome.mini_eval_n_errors,
            claimed_rewards=claimed_rewards if outcome.rewards_per_task else None,
            canary_rewards=canary_rewards if outcome.rewards_per_task else None,
            canary_tasks=outcome.canary_tasks,
            failed_canaries=outcome.failed_canary_tasks,
            review_duration_ms=outcome.review_duration_ms or None,
            review_error=outcome.review_error,
        )

    def _run_full(self, **kwargs):
        """Full-set eval dispatcher. Default ("best") is byte-identical to a
        direct ``eval_runner.run_full(**kwargs)`` call. When
        ``fullset_eval_metric == "avg"`` (env DARWINX_EVAL_FULLSET_METRIC) AND the
        task list is known (non-empty), score as avg@k instead of best-of-N so
        node scores / acceptance optimise the leaderboard metric.

        A WHOLE-JOB infrastructure failure (cluster/tunnel outage that breaks
        every trial) is transient and not the candidate's fault, so retry the
        eval ``DARWINX_EVAL_INFRA_RETRIES`` times (default 2, exponential-ish
        backoff) before letting the :class:`EvalInfrastructureError` propagate
        — which would otherwise mark an otherwise-good node ``failed`` and throw
        away the proposer's work. After retries are exhausted, behaviour is
        identical to before (the error propagates).
        """
        metric = os.environ.get(
            "DARWINX_EVAL_FULLSET_METRIC",
            getattr(self.cfg, "fullset_eval_metric", "best"),
        ).strip().lower()
        task_names = kwargs.get("task_names") or []

        def _call_once():
            if metric == "avg" and not task_names:
                raise ValueError(
                    "DARWINX_EVAL_FULLSET_METRIC=avg requires an explicit task "
                    "list (DARWINX_EVAL_FULLSET_TASKS); refusing to silently fall "
                    "back to best-of-N scoring. (legitimacy audit 2026-07-02)"
                )
            if metric == "avg" and task_names:
                k = int(getattr(self.cfg, "fullset_eval_k_samples", 5))
                return eval_runner.run_full_avg_k(
                    config_path=kwargs.get("config_path"),
                    cwd=kwargs.get("cwd"),
                    task_names=task_names,
                    k_samples=k,
                    job_name=kwargs.get("job_name"),
                    extra_env=kwargs.get("extra_env"),
                    tee_log_path=kwargs.get("tee_log_path"),
                )
            return eval_runner.run_full(**kwargs)

        attempts = _infra_eval_retries() + 1
        for attempt in range(1, attempts + 1):
            try:
                return _call_once()
            except eval_runner.EvalInfrastructureError:
                if attempt >= attempts:
                    raise
                delay = min(120, 20 * attempt)
                self.log.warning(
                    "full eval whole-job INFRA failure (attempt %d/%d); "
                    "transient — retrying in %ds before marking the node failed",
                    attempt, attempts, delay,
                )
                time.sleep(delay)

    def _run_mini_eval(self, mini_tasks: list[str], *, iteration: int, _k_override: int | None = None,
                       _job_suffix: str = "", _cwd: Path | None = None):
        """Run the inner-loop mini-eval, denoised to an avg@k majority vote when
        ``cfg.mini_eval_k_samples > 1``.

        Returns an object exposing ``job_dir`` / ``score`` / ``n_trials`` /
        ``n_errors`` / ``task_rewards`` (the fields ``_run_iteration`` consumes),
        so the call site is identical whether we ran k=1 (legacy single trial)
        or k>=3 (majority vote per task). Reuses ``run_subset_sampled`` so the
        candidate-commit injection / Express relay / cluster path is unchanged.

        ``_job_suffix`` / ``_cwd`` serve the task_mean gate's extra draws (R58/R66): a
        distinct job name, and a parent-commit eval dir. Their defaults change nothing.
        """
        env_k = os.environ.get("DARWINX_EVAL_MINI_EVAL_K", "").strip()
        k = _k_override if _k_override else max(1, int(env_k) if env_k.isdigit() else int(self.cfg.mini_eval_k_samples))
        job_name = f"iter_{iteration}_{self.pipeline_id}{_job_suffix}"
        eval_cwd = _cwd or self.worktree.eval_dir
        tee = getattr(self, "run_log_path", None)
        if k <= 1:
            res = eval_runner.run_subset(
                config_path=self.cfg.config_path, cwd=eval_cwd,
                task_names=mini_tasks, job_name=job_name, tee_log_path=tee,
            )
            # k=1 has no sampling spread; pass-rate degrades to the binary reward.
            try:
                res.task_pass_rates = dict(res.task_rewards)
            except Exception:  # noqa: BLE001 — never break the legacy path
                pass
            return res
        sres = eval_runner.run_subset_sampled(
            config_path=self.cfg.config_path, cwd=eval_cwd,
            task_names=mini_tasks, k_samples=k, job_name=job_name, tee_log_path=tee,
        )
        # Majority vote over k samples -> denoised 0/1 per task. Kept as the
        # binary view for legacy win/canary counting; the fractional pass-rate
        # below is the avg@k-aligned signal the gate now prefers.
        task_rewards = {
            t: (1.0 if rate >= 0.5 else 0.0) for t, (rate, _n) in sres.rates.items()
        }
        # Preserve the raw fractional pass-rate as the graded progress signal.
        task_pass_rates = {t: float(rate) for t, (rate, _n) in sres.rates.items()}
        n_trials = sum(n for _, (_r, n) in sres.rates.items())
        # p1_metric: score on FRACTIONAL avg@k pass-rates (tracks the real
        # objective) instead of the binary majority collapse, when enabled.
        if _fractional_gate_on() and task_pass_rates:
            score = sum(task_pass_rates.values()) / len(task_pass_rates)
        else:
            score = (
                sum(task_rewards.values()) / len(task_rewards) if task_rewards else 0.0
            )
        return SimpleNamespace(
            job_dir=sres.job_dir, score=score, n_trials=n_trials,
            n_errors=0, task_rewards=task_rewards, task_pass_rates=task_pass_rates,
        )

    def _run_mini_eval_screened(self, mini_tasks: list[str], *, iteration: int):
        """k-screen with escalate-on-ambiguity. Runs the cheap k screen; if the
        verdict is BORDERLINE (coin-flip band 0.34-0.67) and DARWINX_GATE_ESCALATE_K>k
        is set, re-runs the SAME tasks at the higher k before the accept/revert
        decision. Protects the rare real improver from k-noise without paying high-k
        on clear-cut cases. Default OFF (env unset => behaviour unchanged).

        Under gate_basis: task_mean the borderline re-run is replaced by
        :meth:`_redraw_ambiguous_claimed`."""
        res = self._run_mini_eval(mini_tasks, iteration=iteration)
        env_k = os.environ.get("DARWINX_EVAL_MINI_EVAL_K", "").strip()
        base_k = max(1, int(env_k) if env_k.isdigit() else int(self.cfg.mini_eval_k_samples))
        try:
            esc_k = int(os.environ.get("DARWINX_GATE_ESCALATE_K", "0") or "0")
        except ValueError:
            esc_k = 0
        if self.cfg.gate_basis == "task_mean":
            return self._redraw_ambiguous_claimed(res, iteration=iteration, base_k=base_k, esc_k=esc_k)
        score = getattr(res, "score", None)
        if esc_k > base_k and score is not None and 0.34 <= float(score) <= 0.67:
            self.log.info(
                "[gate] borderline mini-eval score=%.2f at k=%d -> escalating to k=%d",
                float(score), base_k, esc_k,
            )
            return self._run_mini_eval(mini_tasks, iteration=iteration, _k_override=esc_k)
        return res

    def _redraw_ambiguous_claimed(self, res, *, iteration: int, base_k: int, esc_k: int):
        """gate_basis: task_mean. When ``esc_k`` (DARWINX_GATE_ESCALATE_K) is above the screen k,
        a claimed task whose screen pass rate is exactly 1/3 or 2/3 is re-run alone at ``esc_k``
        and the redrawn rate and sample scores replace the screen's before accept/revert. Clear
        rates (0 or 1) and canaries stay on the cheap screen. The redraw is recorded in
        ``escalate.json`` beside the screen job. Sample scores come from ``hooks.sample_scores``."""
        from .gate_units import node_score, pass_and_partial
        rates = dict(getattr(res, "task_pass_rates", None) or {})
        ambiguous = [
            t for t in (self.claimed_tasks or [])
            if _pass_rate_is_one_or_two_thirds(rates.get(t, -1.0))
        ]
        if not (esc_k > base_k and ambiguous):
            return res
        self.log.info(
            "[gate] claimed tasks at 1/3 or 2/3 %s (k=%d) -> redraw at k=%d before the verdict",
            {t: rates[t] for t in ambiguous}, base_k, esc_k,
        )
        esc = self._run_mini_eval(
            ambiguous, iteration=iteration, _k_override=esc_k, _job_suffix="_escalate",
        )
        rewards = dict(getattr(res, "task_rewards", None) or {})
        esc_rates = dict(getattr(esc, "task_pass_rates", None) or {})
        esc_rewards = dict(getattr(esc, "task_rewards", None) or {})
        scores = self._job_scores(getattr(res, "job_dir", None))
        esc_scores = self._job_scores(getattr(esc, "job_dir", None))
        replaced: dict[str, float] = {}
        for task_id in ambiguous:
            if task_id not in esc_rates:
                self.log.info(
                    "[gate] escalate task %s produced no k=%d rate; keeping the k=%d rate",
                    task_id, esc_k, base_k,
                )
                continue
            rates[task_id] = float(esc_rates[task_id])
            rewards[task_id] = float(esc_rewards.get(
                task_id, 1.0 if rates[task_id] >= 0.5 else 0.0,
            ))
            if esc_scores.get(task_id):
                scores[task_id] = list(esc_scores[task_id])
            replaced[task_id] = rates[task_id]
        means = {t: pass_and_partial(v)[1] for t, v in scores.items()}
        if rates and _fractional_gate_on():
            score = sum(rates.values()) / len(rates)
        else:
            score = sum(rewards.values()) / len(rewards) if rewards else 0.0
        if means:
            score = node_score(means)
        counts = {t: len(v) for t, v in scores.items()}
        n_trials = sum(counts.values()) if counts else int(getattr(res, "n_trials", 0) or 0)
        note = {
            "screen_k": base_k,
            "escalate_k": esc_k,
            "redrawn": dict(replaced),
            "escalate_job_dir": str(getattr(esc, "job_dir", "")),
        }
        try:
            (Path(res.job_dir) / "escalate.json").write_text(
                json.dumps(note, indent=2, sort_keys=True) + "\n"
            )
        except (OSError, TypeError):
            self.log.warning("could not write escalate.json under %s", getattr(res, "job_dir", None))
        self.log.info("[gate] escalate redraw applied %s", note["redrawn"])
        return SimpleNamespace(
            job_dir=res.job_dir, score=score, n_trials=n_trials,
            n_errors=0, task_rewards=rewards, task_pass_rates=rates,
            task_partial_means=means, task_scores=scores,
            task_sample_counts=counts, escalate_job_dir=getattr(esc, "job_dir", None),
        )

    def _mini_eval_net_gain(self, outcome: IterationOutcome) -> int:
        return self._resolver_mini_eval_stats(outcome).net_gain

    def _resolver_mini_eval_stats(self, outcome: IterationOutcome) -> ResolverMiniEvalStats:
        claimed_total = len(self.claimed_tasks)
        claimed_wins = sum(
            1 for t in self.claimed_tasks
            if outcome.rewards_per_task.get(t, 0.0) >= 1.0
        )
        canary_total = len(outcome.canary_tasks)
        canary_failures = len(outcome.failed_canary_tasks)
        claimed_win_rate = claimed_wins / claimed_total if claimed_total else 0.0
        canary_failure_rate = canary_failures / canary_total if canary_total else 0.0
        return ResolverMiniEvalStats(
            claimed_total=claimed_total,
            claimed_wins=claimed_wins,
            canary_total=canary_total,
            canary_failures=canary_failures,
            claimed_win_rate=claimed_win_rate,
            canary_failure_rate=canary_failure_rate,
            rate_margin=claimed_win_rate - canary_failure_rate,
            net_gain=claimed_wins - canary_failures,
        )

    def _resolver_mini_eval_stats_summary(self, stats: ResolverMiniEvalStats) -> str:
        return (
            f"claimed_win_rate={stats.claimed_win_rate:.2f} "
            f"({stats.claimed_wins}/{stats.claimed_total}); "
            f"canary_failure_rate={stats.canary_failure_rate:.2f} "
            f"({stats.canary_failures}/{stats.canary_total}); "
            f"rate_margin={stats.rate_margin:.2f}; net_gain={stats.net_gain}"
        )

    def _resolver_mini_eval_rejection_reason(
        self,
        outcome: IterationOutcome,
        stats: ResolverMiniEvalStats,
    ) -> str:
        failures: list[str] = []
        max_failures = self.cfg.resolver_mini_eval_max_canary_failures
        if max_failures and stats.canary_failures > max_failures:
            failures.append(
                f"canary_failures {stats.canary_failures} above cap {max_failures}"
            )
        min_claimed_rate = self.cfg.resolver_mini_eval_min_claimed_win_rate
        if stats.claimed_win_rate < min_claimed_rate:
            failures.append(
                f"claimed_win_rate {stats.claimed_win_rate:.2f} below "
                f"{min_claimed_rate:.2f}"
            )
        max_canary_rate = self.cfg.resolver_mini_eval_max_canary_failure_rate
        if stats.canary_failure_rate > max_canary_rate:
            failures.append(
                f"canary_failure_rate {stats.canary_failure_rate:.2f} above "
                f"{max_canary_rate:.2f}"
            )
        min_margin = self.cfg.resolver_mini_eval_min_rate_margin
        if stats.rate_margin < min_margin:
            failures.append(f"rate_margin {stats.rate_margin:.2f} below {min_margin:.2f}")
        failed = ", ".join(failures) if failures else "unknown predicate"
        return (
            f"guard tripped (Layer 3): resolver mini-eval policy failed "
            f"({failed}); {self._resolver_mini_eval_stats_summary(stats)}; "
            f"failed canaries: {outcome.failed_canary_tasks}"
        )

    def _reasoned_verdict_decision(self, outcome: IterationOutcome) -> bool | None:
        """v9 slot-upgrade: a reasoned verdict over structured evidence replaces
        the binary ``canary_passed`` screen. Env-gated (DARWINX_GATE_REASONED_VERDICT);
        returns None on any issue so the caller falls back to the scalar path.

        Evidence threaded in (v9): parent before-rates + after-rates per claimed
        task, the trace_qc fault-localization gradient that motivated the change,
        the diff stat, and the edited SURFACE (code vs skill). The verdict also
        emits a forward lesson + directive (gate-as-activation) recorded for the
        next proposal.
        """
        try:
            from . import reasoned_verdict as rv
        except Exception:
            return None
        if not rv.reasoned_verdict_on():
            return None
        try:
            before = self._parent_before_rates()
            claimed = set(self.claimed_tasks or [])
            guards = set(getattr(self, "passing_for_canary", []) or [])

            def _before(t):
                # Prefer the parent's recorded rate; else fall back to what the
                # pipeline KNOWS: claimed tasks are (by definition) the parent's
                # FAILURES (before ~0), guards are drawn from its PASSING set (~1.0).
                # Without this the verdict only saw after-rates and could never
                # confirm a 0->pass gain, so it rejected even genuine improvements.
                b = before.get(t)
                if b is not None:
                    return b
                if t in claimed:
                    return 0.0
                if t in guards:
                    return 1.0
                return None

            deltas: list[dict] = [
                {"task": t, "before_rate": _before(t), "after_rate": r}
                for t, r in (outcome.pass_rates_per_task or {}).items()
            ]
            for t in (outcome.failed_canary_tasks or []):
                deltas.append({"task": f"{t} (regression guard)", "before_rate": 1.0, "after_rate": 0.0})
            surface = self._child_diff_surface()
            # Effective mini-eval k (env override wins) so the GATE knows the
            # true confidence of the rates it's reading.
            _envk = os.environ.get("DARWINX_EVAL_MINI_EVAL_K", "").strip()
            eff_k = (int(_envk) if _envk.isdigit()
                     else int(getattr(self.cfg, "mini_eval_k_samples", 0) or 0)) or None
            # Collective-knowledge activation: feed the campaign-wide digest of how
            # prior edits fared (incl. failed/regressed) into the GATE so the
            # decision aggregates history, not just this node's noisy numbers.
            ck = self._collective_knowledge_for_gate() if _knowledge_gate_on() else None
            # The measured panel null. Without it the GATE reads a +1/45 delta
            # on a panel whose null bar is 30/45 and cannot tell the two apart,
            # which is how a node gets promoted on noise. `load_from_env`
            # returns None unless DARWINX_GATE_PANEL_NULL points at a null file, so
            # campaigns that have not been given one are unaffected.
            from . import null_calibration as _nullcal
            evidence = rv.render_evidence(
                task_deltas=deltas,
                diff_summary=self._child_diff_summary(),
                gradient_digest=getattr(self, "_last_trace_qc_digest", "") or None,
                k_samples=eff_k,
                surface=surface,
                collective_knowledge=ck,
                prune=self._is_prune_node(),
                consolidate=self._is_consolidate_node(),
                complexity=self._complexity_evidence() or None,
                panel_null=_nullcal.load_from_env(),
            )
            verdict = rv.decide(evidence, surface=surface)
            if verdict is None:
                return None
            _routed = os.environ.get("DARWINX_GATE_ROUTED_CODE", "0").strip() == "1"
            _n_reg = len(outcome.failed_canary_tasks or [])
            _nd = _risk_class_downgrade(verdict.decision, surface, _n_reg, routed=_routed)
            if _nd != verdict.decision:
                from dataclasses import replace as _dc_replace
                self.log.info("risk-class guard: %s->%s (surface=%s, %d regression(s))",
                              verdict.decision, _nd, surface, _n_reg)
                verdict = _dc_replace(verdict, decision=_nd)
            # Extension usefulness (DARWINX_GATE_SKILL_FIRE_GATE, default off).
            # Bounded blast radius earns an extension a cheap PROMOTE path; it
            # does not earn it evidence of value. An extension whose cue never
            # matches a task outside the claim pool is a special case, so it is
            # kept as a stepping stone rather than becoming the tip.
            if verdict.decision == "PROMOTE" and surface in ("skill", "plugin"):
                from . import skill_fire as _sf
                if _sf.enabled():
                    _panel = (self.cfg.baseline_logs
                              or (self._node_eval_job_path(self.parent_node)
                                  if self.parent_node else None))
                    _ok, _cues, _hits = _sf.gate(
                        self._child_diff_text() or "",
                        claimed=list(self.claimed_tasks or []),
                        panel_dir=_panel,
                    )
                    if not _ok:
                        from dataclasses import replace as _dc_replace
                        self.log.info(
                            "skill-fire gate: PROMOTE->ARCHIVE (surface=%s cues=%d "
                            "non-claimed hits=%s, need %d)",
                            surface, len(_cues), _hits, _sf.min_nonclaimed(),
                        )
                        verdict = _dc_replace(
                            verdict, decision="ARCHIVE",
                            rationale=(verdict.rationale or "") + " [extension fire-rate unmet]",
                        )
            self.log.info(
                "reasoned verdict: %s (conf %.2f, surface=%s) — %s",
                verdict.decision, verdict.confidence, verdict.surface or "?", verdict.rationale,
            )
            # gate-as-activation: persist the textual gradient for the next proposal
            # regardless of decision (a REJECT still propagates its lesson).
            self._record_verdict_lesson(verdict)
            # ACCEPT/ARCHIVE proceed past the screen; ARCHIVE is sorted into a
            # stepping stone downstream by the hybrid archive. REJECT stops here.
            passed = verdict.accept or verdict.archive
            # Cross-benchmark generality gate (DARWINX_GATE_CROSS_BENCH_GATE): a
            # candidate that passed the in-domain screen is re-scored on a
            # HELD-OUT benchmark it was not evolved against. Regressing there
            # DOWNGRADES it (PROMOTE -> ARCHIVE) rather than destroying it —
            # §1.6 gate-as-enabler: explore liberally in the gate, confirm
            # rigorously downstream. A hard reject here would drop the node from
            # the hybrid archive, and archived specialists are exactly what
            # merge_selection.eligible_candidates recombines; the frozen-tip
            # post-mortem traced 0 merge candidates to precisely that.
            # No-op unless enabled AND configured; never blocks the loop.
            if passed:
                cb_res = self._cross_bench_result()
                if cb_res is not None:
                    from . import cross_bench as cbx
                    new_decision, reason = cbx.apply_cross_bench(
                        verdict.decision, cb_res
                    )
                    self.log.info("[cross-bench] %s", reason)
                    if new_decision.upper() != verdict.decision:
                        from dataclasses import replace as _dc_replace
                        self.log.info("cross-bench: %s->%s",
                                      verdict.decision, new_decision.upper())
                        verdict = _dc_replace(verdict, decision=new_decision.upper())
                        # the downgrade is itself a lesson for the next proposal
                        self._record_verdict_lesson(verdict)
                        passed = verdict.accept or verdict.archive
            # Multi-benchmark regression floor (DARWINX_GATE_MIXTURE_GATE). Where the
            # cross-bench gate holds ONE benchmark out, this one evolves against
            # several and guards each of them: no amount of aggregate gain buys a
            # regression on any single member. Same downgrade-not-destroy shape as
            # above, and it composes with it — both can only lower the decision, so
            # running both is never worse than running either.
            if passed:
                mx = self._mixture_floor_result()
                if mx is not None:
                    from . import multibench as mbx
                    new_decision, reason = mbx.apply_regression_floor(
                        verdict.decision, mx
                    )
                    self.log.info("[mixture] %s", reason)
                    if new_decision.upper() != verdict.decision:
                        from dataclasses import replace as _dc_replace
                        self.log.info("mixture: %s->%s",
                                      verdict.decision, new_decision.upper())
                        verdict = _dc_replace(verdict, decision=new_decision.upper())
                        self._record_verdict_lesson(verdict)
                        passed = verdict.accept or verdict.archive
            return passed
        except Exception as exc:  # noqa: BLE001 — never block the loop
            self.log.warning("reasoned-verdict wiring failed (%s); scalar fallback", exc)
            return None

    def _cross_bench_result(self):
        """Held-out cross-benchmark generality signal.

        Returns ``None`` when disabled / unconfigured / no signal (caller leaves
        the in-domain decision untouched), else the ``CrossBenchVerdict``. The
        caller combines it via ``cross_bench.apply_cross_bench``, which can only
        DOWNGRADE (PROMOTE -> ARCHIVE, keeping the node as a stepping stone) and
        never turns a REJECT into a PROMOTE. Returning the verdict rather than a
        veto boolean is deliberate: a boolean can only destroy the candidate,
        which is the frozen-tip failure §1.6 was written to prevent.

        The parent/root held-out baseline is supplied out-of-band
        (``DARWINX_GATE_HELDOUT_BASELINE``) so no parent re-checkout is needed.
        Fully defensive: any failure => ``None`` (never blocks the loop).
        """
        try:
            from . import cross_bench as cbx
            if not cbx.gate_enabled():
                return None
            tasks = cbx.heldout_tasks()
            baseline = cbx.heldout_baseline()
            if not tasks or not baseline:
                return None
            base_cfg = eval_runner.CodingBenchEvalConfig.from_self_evolve_config(
                self.cfg.config_path
            )
            child_rates = cbx.run_heldout_rates(
                base_cfg,
                tasks,
                config_path=self.cfg.config_path,
                cwd=self.worktree.eval_dir,
                tee_log_path=getattr(self, "run_log_path", None),
            )
            return cbx.cross_bench_verdict(
                baseline,
                child_rates,
                margin=cbx.regression_margin(),
                min_drop=cbx.min_mean_drop(),
            )
        except Exception as exc:  # noqa: BLE001 — never block the loop
            self.log.warning("cross-bench gate skipped (%s)", exc)
            return None

    def _mixture_floor_result(self):
        """Per-benchmark regression floor across the evolved mixture.

        Returns ``None`` when disabled / unconfigured / unmeasurable, so the in-domain
        decision stands untouched. Never raises: a gate that can crash the loop is worse
        than no gate.

        The comparison baseline comes from the spec (``DARWINX_GATE_MIXTURE_SPEC``), which is
        written by the baseline calibration campaign rather than by the evolution. That
        matters more here than in the single-benchmark case: with several benchmarks, a
        drifting yardstick lets a candidate trade one benchmark for another and still look
        like it improved on both.
        """
        try:
            from . import multibench as mbx
            if not mbx.gate_enabled():
                return None
            spec = mbx.load_mixture_spec()
            if not spec.names:
                self.log.warning("[mixture] gate enabled but spec is empty; skipping")
                return None
            base_cfg = eval_runner.CodingBenchEvalConfig.from_self_evolve_config(
                self.cfg.config_path
            )
            def measure(stage, only=None):
                return mbx.run_mixture_stage(
                    base_cfg,
                    spec,
                    stage=stage,
                    only=only,
                    config_path=self.cfg.config_path,
                    cwd=self.worktree.eval_dir,
                    tee_log_path=getattr(self, "run_log_path", None),
                )

            parent_rates = {n: spec.components[n].baseline for n in spec.names}
            tol_sd, min_abs = mbx.tolerance_sd(), mbx.min_abs_drop()

            # Stage 1: the screen. Small sample, wide tolerance -- a healthy candidate clears it
            # and the gate costs a fraction of a full pass. Three benchmarks at the full sample
            # would be hours per promotion, mostly spent confirming that nothing is wrong.
            got = measure("screen")
            if not got.rates:
                return None
            screen = mbx.regression_floor_verdict(
                parent_rates, got.rates, spec,
                tol_sd=tol_sd, min_abs=min_abs, n_used=got.n_used,
            )
            self.log.info("[mixture] screen: %s", screen.detail)
            if screen.passed:
                fit = mbx.mixture_fitness(got.rates, spec, gain_cap=mbx.gain_cap_sd())
                self.log.info("[mixture] %s", fit.detail)
                return screen

            # Stage 2: only the benchmarks that looked bad, at the full sample. A screen-sized
            # drop is weak evidence -- at 25 tasks its tolerance is ~11 points wide, so what
            # crosses it is often still noise. Vetoing on the screen alone would reject good
            # candidates; confirming costs one pass on one benchmark. The screen sample is a
            # prefix of the full one, so this adds tasks rather than repeating them.
            self.log.info("[mixture] escalating to the full sample on: %s",
                          ", ".join(screen.regressed))
            confirm = measure("full", only=list(screen.regressed))
            rates = {**got.rates, **confirm.rates}
            n_used = {**got.n_used, **confirm.n_used}
            final = mbx.regression_floor_verdict(
                parent_rates, rates, spec, tol_sd=tol_sd, min_abs=min_abs, n_used=n_used,
            )
            self.log.info("[mixture] confirm: %s", final.detail)
            fit = mbx.mixture_fitness(rates, spec, gain_cap=mbx.gain_cap_sd())
            self.log.info("[mixture] %s", fit.detail)
            return final
        except Exception as exc:  # noqa: BLE001 — never block the loop
            self.log.warning("mixture gate skipped (%s)", exc)
            return None

    def _parent_before_rates(self) -> dict[str, float]:
        """Best-effort parent per-task pass-rates for the claimed tasks, so the
        verdict sees true before->after gain (not just after-rates). Returns {}
        if no recorded rates are available; never raises."""
        try:
            node = self.parent_node
            for attr in ("task_pass_rates", "pass_rates_per_task", "task_rewards"):
                rates = getattr(node, attr, None)
                if isinstance(rates, dict) and rates:
                    return {t: float(v) for t, v in rates.items()}
        except Exception:
            pass
        return {}

    def _worktree_monet_dir(self):
        """The per-node WORKTREE's monet_code dir (where the proposer's edit lives),
        not the shared repo. The reasoned verdict runs at the mini-eval screen BEFORE
        the iteration commit, so the candidate change is uncommitted in this worktree."""
        wt = getattr(self, "worktree", None)
        for attr in ("monet_dir", "eval_dir"):
            d = getattr(wt, attr, None) if wt else None
            if d:
                return d
        return None

    def _child_diff_text(self) -> str | None:
        """Full unified diff of the candidate vs the parent commit, taken from the
        per-node worktree's working tree (so it captures the proposer's change whether
        or not it has been committed yet). Used to classify the edited surface and to
        give the reasoned verdict the actual diff."""
        try:
            import subprocess
            md = self._worktree_monet_dir()
            if not (self.parent_node and self.parent_node.commit_sha and md):
                return None
            r = subprocess.run(
                ["git", "-C", str(md), "diff", str(self.parent_node.commit_sha)],
                capture_output=True, text=True, timeout=30,
            )
            return (r.stdout or "").strip() or None
        except Exception:
            return None

    def _diff_line_counts(self) -> tuple[int, int]:
        """(removed, added) real line counts of the candidate vs its parent commit.

        Used to verify a PRUNE node actually shrank the agent. File headers
        (``---``/``+++``) are excluded so a pure file deletion is not miscounted.
        Returns (0, 0) if the diff cannot be read, which makes a prune fall through
        to the phantom guard rather than be accepted on missing evidence.
        """
        removed = added = 0
        for line in (self._child_diff_text() or "").splitlines():
            if line.startswith("-") and not line.startswith("---"):
                removed += 1
            elif line.startswith("+") and not line.startswith("+++"):
                added += 1
        return removed, added

    def _child_diff_surface(self) -> str:
        """Classify the candidate's edited surface: code / skill / mixed / none."""
        try:
            from . import generalization
            return generalization.classify_diff_surface(self._child_diff_text() or "")
        except Exception:
            return ""

    def _record_verdict_lesson(self, verdict) -> None:
        """Append the verdict's transferable lesson + directive to a campaign-wide
        JSONL store (gate-as-activation forward-flow). Never raises."""
        if not (getattr(verdict, "lesson", "") or getattr(verdict, "next_directive", "")):
            return
        try:
            import json as _json, time as _time
            rec = {
                "ts": _time.time(),
                "node": getattr(self.child_node, "id", None),
                "surface": getattr(verdict, "surface", ""),
                # Marks subtraction nodes so a campaign's add-vs-remove balance is
                # recoverable from this file alone (scripts/surface_attribution.py
                # reads it), which is what the ablation needs to report.
                "prune": self._is_prune_node(),
                "consolidate": self._is_consolidate_node(),
                "decision": verdict.decision,
                "lesson": verdict.lesson,
                "next_directive": verdict.next_directive,
            }
            with open(self.campaign_dir / "verdict_lessons.jsonl", "a") as fh:
                fh.write(_json.dumps(rec) + "\n")
        except Exception as exc:  # noqa: BLE001
            self.log.debug("verdict lesson record skipped: %s", exc)

    def _child_diff_summary(self) -> str | None:
        """Best-effort ``git diff --stat`` of the candidate (per-node worktree) vs the
        parent commit — captures uncommitted screen-time changes (see _child_diff_text)."""
        try:
            import subprocess
            md = self._worktree_monet_dir()
            if not (self.parent_node and self.parent_node.commit_sha and md):
                return None
            r = subprocess.run(
                ["git", "-C", str(md), "diff", "--stat", str(self.parent_node.commit_sha)],
                capture_output=True, text=True, timeout=30,
            )
            return (r.stdout or "").strip()[:2000] or None
        except Exception:
            return None

    def _mixture_floor_allows(self, passed: bool) -> bool:
        """``passed`` from the legacy canary screen, with the multi-benchmark floor applied.

        WHY THIS EXISTS
            The floor used to be reachable only from :meth:`_reasoned_verdict_decision`, which
            returns None unless DARWINX_GATE_REASONED_VERDICT=1. So a campaign could set
            DARWINX_GATE_MIXTURE_GATE=1, name a three-benchmark spec, log nothing unusual, and evolve
            against one benchmark with no cross-benchmark guard at all -- the exact failure the
            mixture exists to prevent, and invisible because the fallback path is silent by design.

            The floor does not depend on the reasoned verdict for anything. It compares measured
            rates against spec baselines, and it can only downgrade. So it belongs on both paths.

        WHY THIS IS STRICTER THAN THE REASONED-VERDICT PATH
            There, the floor *downgrades*: promote becomes archive, and the commit survives as a
            stepping stone with the reason recorded for the next proposal. That needs a decision with
            more than two values. Here there are two -- keep the iteration or revert it -- so a
            downgrade and a no-op are the same thing, and routing through apply_regression_floor
            would make the floor decorative on this path. A confirmed regression therefore reverts.

            It is a *confirmed* one: the floor escalates a screen-stage drop to the full sample
            before returning passed=False, so this is not a single noisy 25-task read.

        A rejected candidate is not measured: the floor's job is to stop a candidate the in-domain
        signal likes, and paying 75 trials to confirm a rejection is the most expensive way to learn
        nothing. Never raises -- a gate that can crash the loop is worse than no gate.
        """
        if not passed:
            return False
        try:
            from . import multibench as mbx
            if not mbx.gate_enabled():
                return True
            mx = self._mixture_floor_result()
            if mx is None:
                return True
            if mx.passed:
                self.log.info("[mixture] floor ok; %s", mx.detail)
                return True
            self.log.info("[mixture] floor regressed %s; reverting the iteration; %s",
                          ", ".join(mx.regressed) or "?", mx.detail)
            return False
        except Exception as exc:  # noqa: BLE001 -- never block the loop
            self.log.warning("[mixture] floor wiring failed (%s); in-domain decision stands", exc)
            return True

    def _mini_eval_accepts(self, outcome: IterationOutcome) -> bool:
        if self.cfg.gate_basis == "task_mean" and self.cfg.pipeline_kind != "regression_resolve":
            return self._task_mean_accepts(outcome)
        if self.cfg.pipeline_kind != "regression_resolve":
            rv = self._reasoned_verdict_decision(outcome)
            if rv is not None:
                return rv
            return self._mixture_floor_allows(outcome.canary_passed)
        stats = self._resolver_mini_eval_stats(outcome)
        max_failures = self.cfg.resolver_mini_eval_max_canary_failures
        if max_failures and stats.canary_failures > max_failures:
            return False
        return (
            stats.claimed_win_rate >= self.cfg.resolver_mini_eval_min_claimed_win_rate
            and (
                stats.canary_failure_rate
                <= self.cfg.resolver_mini_eval_max_canary_failure_rate
            )
            and stats.rate_margin >= self.cfg.resolver_mini_eval_min_rate_margin
        )

    # ── gate_basis: task_mean (R29 and the canary loop: R42, R51, R58, R63, R66) ────────────
    # Everything below runs only when cfg.gate_basis == "task_mean". The per-task sample
    # scores come from the benchmark through self.hooks.sample_scores(job_dir).

    def _job_scores(self, job) -> dict[str, list[float]]:
        """task -> sample scores of one eval job, via the benchmark hook; {} when unreadable."""
        if not job:
            return {}
        try:
            got = self.hooks.sample_scores(job) or {}
        except Exception as exc:  # noqa: BLE001 — a hook must never break the gate
            self.log.warning("sample_scores(%s) failed: %s", job, exc)
            return {}
        return {str(t): [float(v) for v in vals] for t, vals in got.items() if vals}

    def _task_mean_accepts(self, outcome: IterationOutcome) -> bool:
        """The task_mean Layer-3 decision for a non-resolver node: an env-lane node takes the
        env gate, a code-lane node the code gate; otherwise the reasoned verdict when it is on,
        else the skill gate."""
        if self._is_env_node():
            return self._env_gate_accepts(outcome)
        if self._is_code_node():
            return self._code_gate_accepts(outcome)
        rv = self._reasoned_verdict_decision(outcome)
        if rv is not None:
            return rv
        return self._skill_gate_accepts(outcome)

    # ── Lanes (skill_rate / env_rate): skill, code and env nodes ─────────────────────────
    # With both rates unset (the default) every node is a skill node: MAIN's single lane.

    def _env_rate(self) -> float:
        """Fraction of nodes drawn as env nodes (``env_rate``); unset = 0."""
        try:
            return min(1.0, max(0.0, float(self.cfg.env_rate or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    def _is_code_node(self) -> bool:
        """Whether this node is in the code lane: ``skill_rate`` 0 with no env lane.
        ``skill_rate`` unset (the default) never draws one."""
        if self.cfg.skill_rate is None:
            return False
        cached = self.__dict__.get("_code_node")
        if cached is not None:
            return cached
        skill = self.cfg.skill_rate
        decided = skill is not None and float(skill) <= 0.0 and self._env_rate() <= 0.0
        self._code_node = decided
        if decided:
            self._record_variant_kind("code")
            self.log.info("CODE node: edits the code lane's scope only (skill_rate=0)")
        return decided

    def _is_env_node(self) -> bool:
        """Whether this node is in the env lane, drawn from a hash of the pipeline id at
        ``env_rate`` (1 draws every node). ``env_rate`` unset (the default) never draws one."""
        if not self.cfg.env_rate:
            return False
        cached = self.__dict__.get("_env_node")
        if cached is not None:
            return cached
        decided = False
        try:
            rate = self._env_rate()
            if rate >= 1.0:
                decided = True
            elif rate > 0.0:
                import hashlib
                digest = hashlib.sha1(f"env:{self.pipeline_id}".encode()).digest()
                decided = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF < rate
        except Exception as exc:  # noqa: BLE001
            self.log.debug("env lottery skipped (%s); treating as a skill node", exc)
            decided = False
        self._env_node = decided
        if decided:
            self._record_variant_kind("env")
            self.log.info("ENV node: edits the env lane's scope only (rate=%.2f, target=%s)",
                          self._env_rate(), self.cfg.env_target or "")
        return decided

    def _is_lane_node(self) -> bool:
        """An env or code node: no skill-node evidence, its own template, scope and gate."""
        return self._is_env_node() or self._is_code_node()

    def _lane_scope(self, lane: str) -> dict:
        """``hooks.lane_scope(lane)`` normalised: ``allow`` / ``deny`` path prefixes (with a
        trailing slash), ``tree`` and ``python`` ("" = this interpreter); {} when the benchmark
        gives none or the hook fails."""
        try:
            got = self.hooks.lane_scope(lane) or {}
        except Exception as exc:  # noqa: BLE001 — a hook must never break the iteration
            self.log.warning("lane_scope(%s) failed: %s", lane, exc)
            return {}
        if not isinstance(got, dict):
            return {}

        def prefixes(key: str) -> list[str]:
            return [str(p).strip().strip("/") + "/" for p in (got.get(key) or []) if str(p).strip("/ ")]

        out = {"allow": prefixes("allow"), "deny": prefixes("deny"),
               "tree": str(got.get("tree") or "").strip().strip("/"),
               "python": str(got.get("python") or "").strip()}
        return out if out["allow"] else {}

    def _lane_scope_violations(self, diff_text: str) -> list[str]:
        """Layer 2 for a lane node: every changed path must sit under the lane's ``allow``
        prefixes and outside its ``deny`` prefixes. The lineage bookkeeping files (R37(5)) are
        exempt. No scope from the benchmark: nothing to check."""
        lane = "env" if self._is_env_node() else "code"
        scope = self._lane_scope(lane)
        if not scope:
            return []
        lf = self._lineage_files()
        out: list[str] = []
        for path in dict.fromkeys(_diff_paths(diff_text or "")):
            if lf.is_bookkeeping(path):
                continue
            if not any(path.startswith(a) for a in scope["allow"]):
                out.append(f"{lane}-scope: {path} is outside {', '.join(scope['allow'])}")
            elif any(path.startswith(d) for d in scope["deny"]):
                out.append(f"{lane}-scope: {path} is inside {', '.join(scope['deny'])}")
        return out

    def _gate_tolerance(self) -> str:
        """R42: ``fixed`` (0.05 claimed / regression margin canary) or ``parent_sd``."""
        mode = str(getattr(self.cfg, "gate_tolerance", "fixed") or "fixed")
        return mode if mode in ("fixed", "parent_sd") else "fixed"

    def _canary_escalate_k(self) -> int:
        """Extra samples drawn per tripped canary (and, with escalate_claimed, per deciding
        claimed task). 0 / unset leaves the screen decision."""
        try:
            return max(0, int(self.cfg.canary_escalate_k or 0))
        except (TypeError, ValueError):
            return 0

    def _attach_task_mean_scores(self, outcome: IterationOutcome, mini) -> None:
        """Per-task sample scores of the mini-eval onto the outcome; the pass rate becomes the
        share of samples above 0.99 and the mini-eval score the mean of per-task means."""
        from .gate_units import node_score, units_from_scores
        scores = getattr(mini, "task_scores", None)
        if not isinstance(scores, dict):
            scores = self._job_scores(getattr(mini, "job_dir", None))
        scores = {str(t): [float(v) for v in vals] for t, vals in scores.items() if vals}
        rates, means = units_from_scores(scores)
        outcome.scores_per_task = scores
        outcome.partial_means_per_task = means
        if rates:
            outcome.pass_rates_per_task = {**outcome.pass_rates_per_task, **rates}
        if means:
            outcome.mini_eval_score = node_score(means)

    def _claimed_mean_verdict(self, outcome: IterationOutcome, label: str) -> str:
        """R29 mini-eval rule over the claimed tasks' mean scores.

        ``missing`` when a claimed task has no child measurement; ``down`` when a
        claimed child mean is below parent mean - tol (0.05, or R42's parent sd); ``keep``
        when at least one meets ``claim_rose``; otherwise ``no_change``. Parent means come
        from the parent's stored k samples. A task without sample scores on a side uses that
        side's pass rate, which is its mean under a binary grader.
        """
        from .gate_units import claim_tolerance, claimed_verdict, format_mean
        mode = self._gate_tolerance()
        child: dict[str, float] = {}
        parent: dict[str, float] = {}
        tol: dict[str, float] = {}
        for task in self.claimed_tasks:
            mean = (outcome.partial_means_per_task or {}).get(task)
            if mean is None:
                mean = outcome.pass_rates_per_task.get(task)
            if mean is None:
                self.log.info("%s gate: %s has no k-sample mean", label, task)
                return "missing"
            rate, parent_mean, source = self._parent_ksample_pass_rate(task)
            if parent_mean is None:
                parent_mean = rate
            if parent_mean is None:
                parent_mean, source = 0.0, "root baseline absent"
            try:   # the printed ``mean 0.62 (3/5)`` and, in parent_sd mode, the R42 tolerance
                parent_scores = self._parent_ksample_scores(task)[0]
            except Exception:  # noqa: BLE001 — the print must not decide
                parent_scores = []
            child[task], parent[task] = float(mean), float(parent_mean)
            tol[task] = claim_tolerance(parent_scores, mode)
            self.log.info(
                "%s gate %s child %s parent %s child_mean=%.3f parent_mean=%.3f tol=%.3f source=%s",
                label, task, format_mean((outcome.scores_per_task or {}).get(task)),
                format_mean(parent_scores), child[task], parent[task], tol[task], source,
            )
        verdict, tasks = claimed_verdict(child, parent, tol)
        self.log.info("%s gate verdict %s %s", label, verdict, tasks)
        return verdict

    def _code_gate_accepts(self, outcome: IterationOutcome) -> bool:
        """R29: claimed means within tolerance of the parent, one up per claim_rose; canaries
        hold (the comparison already stored on the outcome)."""
        if not outcome.canary_passed:
            self.log.info("code gate: canary did not hold %s", outcome.failed_canary_tasks)
            return False
        return self._claimed_mean_verdict(outcome, "code") == "keep"

    def _skill_gate_accepts(self, outcome: IterationOutcome) -> bool:
        """Same rule as the code gate, for a skill (default-lane) node. A flat child is
        ``no_change``; ``_skill_gate_detail`` records why."""
        self._skill_gate_detail = "reject"
        if not outcome.canary_passed:
            self._skill_gate_detail = "canary"
            self.log.info("skill gate: canary did not hold %s", outcome.failed_canary_tasks)
            return False
        verdict = self._claimed_mean_verdict(outcome, "skill")
        self._skill_gate_detail = verdict
        return verdict == "keep"

    def _env_gate_accepts(self, outcome: IterationOutcome) -> bool:
        """Env node: the canaries hold, and every env repro test passes on the node's env
        patches where it fails or hangs on the parent's. The fault counts are a report only."""
        self._env_gate_error = None
        if not outcome.canary_passed:
            self.log.info("env gate: canary did not hold %s", outcome.failed_canary_tasks)
            return False
        tasks = self._env_theme_tasks()
        child = self._fault_count(getattr(outcome, "mini_eval_job_dir", None), tasks)
        parent, source = self._parent_fault_count(tasks)
        self.log.info("env report infra+variance child=%s parent=%s source=%s (not a gate)",
                      child, parent, source)
        return self._env_repro_holds()

    def _env_theme_tasks(self) -> list[str]:
        return [str(task) for task in (self.cfg.subset_tasks or [])]

    def _fault_count(self, job_dir, tasks: list[str]) -> int | None:
        """Void (infra) samples plus tasks whose sample scores are not all equal, from
        ``hooks.sample_scores(samples=True)``; None without at least two samples of a task."""
        if not job_dir or not Path(job_dir).is_dir():
            return None
        try:
            rows = self.hooks.sample_scores(job_dir, samples=True) or {}
        except Exception as exc:  # noqa: BLE001 — a report must never break the gate
            self.log.warning("sample_scores(%s) failed: %s", job_dir, exc)
            return None
        wanted = {self._base_task(t) for t in tasks}
        infra, vary, most = 0, 0, 0
        for task, samples in rows.items():
            if wanted and self._base_task(task) not in wanted:
                continue
            samples = [r for r in samples if isinstance(r, dict)]
            most = max(most, len(samples))
            infra += sum(1 for r in samples if r.get("void"))
            scores = {round(float(r.get("score") or 0.0), 4) for r in samples if not r.get("void")}
            vary += int(len(scores) > 1)
        return None if most < 2 else infra + vary

    def _parent_fault_count(self, tasks: list[str]) -> tuple[int | None, str]:
        """``_fault_count`` of the nearest ancestor with a readable eval job."""
        node = self.parent_node
        seen: set[str] = set()
        while node is not None and node.id not in seen:
            seen.add(node.id)
            jobs: list[str] = []
            if getattr(node, "job_log_path", None):
                jobs.append(str(node.job_log_path))
            try:
                rows = self.conn.execute(
                    "SELECT job_log_path FROM node_evals WHERE node_id = ? AND job_log_path IS NOT NULL",
                    (node.id,),
                ).fetchall()
                jobs.extend(str(row[0]) for row in rows if row[0])
            except Exception as exc:  # noqa: BLE001 — a report must never break the gate
                self.log.debug("node_evals lookup for %s failed: %s", node.id, exc)
            for job in jobs:
                count = self._fault_count(job, tasks)
                if count is not None:
                    return count, job
            if not node.parent_id:
                break
            node = tree.get_node(self.conn, node.parent_id)
        return None, ""

    def _note_gate_error(self, message: str) -> bool:
        self._env_gate_error = message
        self.log.info("%s", message)
        return False

    def _apply_env_patches(self, repo_root: Path, patch_dir: Path) -> bool:
        """Apply ``patch_dir``'s env patches to ``repo_root`` through ``hooks.env_gate``; a
        refusal (or a hook error) is a gate error."""
        try:
            refused = self.hooks.env_gate(repo_root, patch_dir)
        except Exception as exc:  # noqa: BLE001
            refused = f"{type(exc).__name__}: {exc}"
        if refused:
            return self._note_gate_error(f"env gate error: {refused}")
        return True

    def _run_repro(self, python: str, test: Path, tree_dir: Path, timeout_s: int) -> int:
        """Run one env repro test against one tree. 124 = still running at the cap."""
        try:
            proc = subprocess.run([python, str(test), str(tree_dir)], timeout=timeout_s,
                                  capture_output=True, text=True, check=False)
        except subprocess.TimeoutExpired:
            return 124
        return int(proc.returncode)

    def _copy_tree(self, src_root: Path, dest_root: Path, name: str) -> bool:
        src = src_root / name
        if not name or not src.is_dir():
            return False
        dest = dest_root / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        return True

    def _env_repro_holds(self) -> bool:
        """Each ``<env dir>/test_*.py`` fails (exit 1) or hangs on the parent's tree with the
        parent's env patches and exits 0 on it with the node's. The env dir is the first
        ``allow`` prefix of ``hooks.lane_scope("env")``, the tree its ``tree``, and the tests run
        under its ``python`` (default: this interpreter). Any other exit, or a missing piece, is a
        gate error, not a reproduction."""
        if self.worktree is None or self.parent_node is None:
            return self._note_gate_error("env gate error: no worktree or parent")
        scope = self._lane_scope("env")
        if not scope or not scope["tree"]:
            return self._note_gate_error("env gate error: the benchmark gives no env lane scope")
        env_dir = scope["allow"][0].rstrip("/")
        monet = Path(self.worktree.monet_dir)
        tests = sorted(monet.glob(f"{env_dir}/test_*.py"))
        if not tests:
            return self._note_gate_error(f"env gate error: no {env_dir}/test_*.py")
        parent_sha = self.parent_node.commit_sha or ""
        if not parent_sha:
            return self._note_gate_error("env gate error: parent commit missing")
        python = scope.get("python") or sys.executable
        name = scope["tree"]
        import tempfile
        scratch = Path(tempfile.mkdtemp(prefix="env-parent-"))
        parent_tree = Path(tempfile.mkdtemp(prefix="env-parent-tree-"))
        node_tree = Path(tempfile.mkdtemp(prefix="env-node-tree-"))
        try:
            added = subprocess.run(["git", "worktree", "add", "--detach", str(scratch), parent_sha],
                                   cwd=str(monet), capture_output=True, text=True, check=False)
            if added.returncode != 0:
                return self._note_gate_error(
                    "env gate error: parent worktree failed " + (added.stderr or "")[:200])
            if not (self._copy_tree(scratch, parent_tree, name)
                    and self._copy_tree(scratch, node_tree, name)):
                return self._note_gate_error(f"env gate error: {name}/ missing at the parent")
            if not self._apply_env_patches(parent_tree, scratch / env_dir):
                return False
            if not self._apply_env_patches(node_tree, monet / env_dir):
                return False
            for test in tests:
                parent_code = self._run_repro(python, test, parent_tree / name, 60)
                self.log.info("env repro parent %s exit=%s", test.name, parent_code)
                if parent_code not in (1, 124):
                    return self._note_gate_error(
                        f"env gate error: parent exit {parent_code} is not a reproduction")
                node_code = self._run_repro(python, test, node_tree / name, 60)
                self.log.info("env repro node %s exit=%s", test.name, node_code)
                if node_code != 0:
                    if node_code not in (1, 124):
                        return self._note_gate_error(f"env gate error: node exit {node_code}")
                    return False
            return True
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(scratch)],
                           cwd=str(monet), capture_output=True, text=True, check=False)
            shutil.rmtree(scratch, ignore_errors=True)
            shutil.rmtree(parent_tree, ignore_errors=True)
            shutil.rmtree(node_tree, ignore_errors=True)

    def _prior_lane_attempts(self) -> str:
        """Verdicts already recorded on this lane's nodes in this campaign: the reasoned verdict
        in the node's notes, else an iteration reason that says NO-GO. "" for a skill node."""
        if self._is_env_node():
            wanted = "env"
        elif self._is_code_node():
            wanted = "code"
        else:
            return ""
        lines: list[str] = []
        for nid, kind in self._variant_kinds().items():
            if kind != wanted:
                continue
            verdict = ""
            try:
                row = self.conn.execute("SELECT notes FROM nodes WHERE campaign = ? AND id = ?",
                                        (self.cfg.campaign, nid)).fetchone()
            except Exception:  # noqa: BLE001 — no notes column (MAIN's schema)
                row = None
            if row is not None:
                try:
                    notes = json.loads(row[0] or "{}")
                except (TypeError, json.JSONDecodeError):
                    notes = {}
                if isinstance(notes, dict) and notes.get("excluded_from_selection"):
                    continue
                if isinstance(notes, dict):
                    verdict = str(notes.get("reasoned_verdict") or "").strip()
            if not verdict:
                try:
                    reason = self.conn.execute(
                        "SELECT reason FROM iteration_outcomes WHERE campaign = ? AND node_id = ? "
                        "AND reason LIKE '%NO-GO%' ORDER BY iteration", (self.cfg.campaign, nid),
                    ).fetchone()
                except Exception:  # noqa: BLE001
                    reason = None
                if reason is not None:
                    verdict = str(reason[0] or "").strip()
            if verdict:
                lines.append(f"- {nid}\n{verdict}")
        return "\n\n".join(lines) if lines else "(none)"

    def _lane_template(self) -> str:
        """env_implement.md / code_implement.md for a lane node (analyze and implement alike).
        Core ships neither: they come from ``prompt_dir`` (or DARWINX_GATE_PROMPT_DIR)."""
        name = "env_implement.md" if self._is_env_node() else "code_implement.md"
        if not self._template_path(name).is_file():
            raise FileNotFoundError(
                f"{name}: a {name.split('_')[0]} lane node needs this template in prompt_dir")
        return name

    def _lane_context(self, ctx: dict) -> dict:
        """The lane templates' slots, added only for a lane node."""
        return {**ctx,
                "env_target": self.cfg.env_target or "",
                "env_target_doc": self.cfg.env_target_doc or "",
                "env_dossier": "",
                "code_theme": self.cfg.code_theme or "",
                "code_trace": self.cfg.code_trace or "",
                "prior_attempts": self._prior_lane_attempts(),
                "plan_text": ctx.get("plan_text", "")}

    def _task_mean_failed_canaries(self, outcome: IterationOutcome, canary: list[str],
                                   i: int) -> list[str]:
        """R29 canary floor: a canary fails when its child mean falls below the parent's
        k-sample mean minus the regression margin (R42 leaves this floor fixed).

        Before the verdict: R66 re-runs an all-zero task on a strong parent (only with
        ``rerun_allzero_parent_min``). With ``canary_escalate_k`` a tripped canary draws that
        many extra samples on child and parent (R58: one batch; R51: not when even the best
        case cannot hold) and is judged on the pooled means; with ``escalate_claimed`` the
        deciding claimed tasks join the same batch (R63).
        """
        from .gate_units import canary_holds, escalation_unreachable, format_mean, pass_and_partial
        self._pooled_parent = {}                   # R63: task -> parent scores incl. resamples
        self._suspect_lines = []
        self._gate_jobs = []                       # R61: (side, job dir) of the extra draws
        margin = _regression_margin()
        extra = self._canary_escalate_k()
        if self.cfg.rerun_allzero_parent_min is not None:
            def _parent_mean_of(task: str):
                scores = self._parent_ksample_scores(task)[0]
                return pass_and_partial(scores)[1] if scores else None

            try:
                replaced, self._suspect_lines = self._rerun_suspected_infra(
                    outcome.mini_eval_job_dir, list(self.claimed_tasks or []) + list(canary or []),
                    parent_mean_of=_parent_mean_of, iteration=i, suffix="_rerun_infra")
            except Exception as exc:  # noqa: BLE001 — the zeros stand
                self.log.warning("suspected-infra check failed: %s", exc)
                replaced = {}
            for task_id, scores in replaced.items():
                child_rate, child_mean = pass_and_partial(scores)
                outcome.scores_per_task[task_id] = list(scores)
                outcome.pass_rates_per_task[task_id] = child_rate
                outcome.partial_means_per_task[task_id] = child_mean
                outcome.rewards_per_task[task_id] = 1.0 if child_rate >= 0.5 else 0.0
        escalate: dict[str, list[float]] = {}     # R58: tripped canaries, escalated as one batch
        verdict: dict[str, bool] = {}
        for task_id in canary:
            child_scores = list(outcome.scores_per_task.get(task_id) or [])
            child_mean = outcome.partial_means_per_task.get(task_id)
            if child_mean is None:
                child_mean = outcome.pass_rates_per_task.get(task_id)
            if child_mean is None:
                continue
            parent_scores, source = self._parent_ksample_scores(task_id)
            if not parent_scores:
                self.log.info(
                    "canary %s child %s has no parent k-sample mean; not a regression",
                    task_id, format_mean(child_scores),
                )
                continue
            parent_mean = pass_and_partial(parent_scores)[1]
            self.log.info(
                "canary %s child %s parent %s floor=%.3f tol=%.3f source=%s",
                task_id, format_mean(child_scores), format_mean(parent_scores),
                parent_mean - margin, margin, source,
            )
            holds = canary_holds(child_mean, parent_mean, margin)
            if not holds and extra > 0:
                # R51: no escalation when even all-1.0 extra samples cannot reach the floor.
                skip_note = escalation_unreachable(
                    child_scores or [child_mean], parent_scores, margin, extra,
                    parent_redrawn=len(parent_scores) < 6)   # the batch redraws a parent < 6
                if skip_note:
                    self.log.info("canary %s %s", task_id, skip_note)
                    outcome.escalation_notes[task_id] = skip_note
                else:
                    escalate[task_id] = parent_scores      # R58: drawn below, in one batch
            verdict[task_id] = holds
        if self.cfg.escalate_claimed:
            claimed_escalate = self._claimed_escalation(outcome, set(escalate) | set(canary or []))
            for task_id, parent_scores in claimed_escalate.items():
                escalate.setdefault(task_id, parent_scores)
        outcome.escalation_raw = {
            t: (list(outcome.scores_per_task.get(t) or []), list(escalate[t])) for t in escalate}
        if escalate:
            try:
                pooled = self._escalate_tripped_canaries(dict(escalate), i, outcome.mini_eval_job_dir)
            except Exception as exc:  # noqa: BLE001 — keep the screen trips
                for task_id in escalate:
                    self.log.warning("canary escalation failed for %s: %s", task_id, exc)
                pooled = {}
            for task_id, (pooled_parent, pooled_child) in pooled.items():
                if pooled_parent and pooled_child:
                    child_rate, child_mean = pass_and_partial(pooled_child)
                    parent_mean = pass_and_partial(pooled_parent)[1]
                    outcome.scores_per_task[task_id] = pooled_child
                    outcome.pass_rates_per_task[task_id] = child_rate
                    outcome.partial_means_per_task[task_id] = child_mean
                    outcome.rewards_per_task[task_id] = 1.0 if child_rate >= 0.5 else 0.0
                    self._pooled_parent[task_id] = list(pooled_parent)    # R63: the verdicts read it
                    if task_id in verdict:
                        verdict[task_id] = canary_holds(child_mean, parent_mean, margin)
        return [t for t in verdict if not verdict[t]]

    def _parent_ksample_scores(self, task: str) -> tuple[list[float], str]:
        """The parent's k sample scores for ``task`` and where they came from.

        This iteration's pooled escalation resamples first (R63). Then the nearest ancestor:
        per node its mini-eval jobs (a parent top-up is one), its own job, its stored evals.
        A job with fewer than 2 samples of the task is skipped.
        """
        from .gate_units import ancestor_scores
        pooled = (self.__dict__.get("_pooled_parent") or {}).get(task)
        if pooled:
            return list(pooled), "pooled with escalation resamples"

        def jobs_of(node) -> list[str]:
            jobs: list[str] = []
            try:
                rows = self.conn.execute(
                    "SELECT mini_eval_job_path FROM iteration_outcomes "
                    "WHERE node_id = ? AND mini_eval_job_path IS NOT NULL "
                    "ORDER BY created_at DESC",
                    (node.id,),
                ).fetchall()
                jobs.extend(str(row[0]) for row in rows if row[0])
            except Exception:  # noqa: BLE001, S110 — a DB without the table has no jobs
                pass
            if getattr(node, "job_log_path", None):
                jobs.append(str(node.job_log_path))
            try:
                rows = self.conn.execute(
                    "SELECT job_log_path FROM node_evals "
                    "WHERE node_id = ? AND job_log_path IS NOT NULL "
                    "ORDER BY created_at DESC",
                    (node.id,),
                ).fetchall()
                jobs.extend(str(row[0]) for row in rows if row[0])
            except Exception:  # noqa: BLE001, S110 — a DB without the table has no jobs
                pass
            return jobs

        return ancestor_scores(self.parent_node, lambda nid: tree.get_node(self.conn, nid),
                               jobs_of, task, self._job_scores)

    def _parent_ksample_pass_rate(self, task: str) -> tuple[float | None, float | None, str]:
        """Nearest ancestor k-sample (pass rate, mean score, source) for ``task``."""
        from .gate_units import pass_and_partial
        scores, source = self._parent_ksample_scores(task)
        if not scores:
            return None, None, ""
        rate, mean = pass_and_partial(scores)
        return rate, mean, source

    def _parent_sample_counts(self, task: str) -> tuple[int, int] | None:
        """(passes, n) from the same ancestor job the parent k-rate uses."""
        from .gate_units import PASS_ABOVE
        scores, _source = self._parent_ksample_scores(task)
        if not scores:
            return None
        return sum(1 for value in scores if value > PASS_ABOVE), len(scores)

    # ── parent top-up (gate_basis: task_mean) ────────────────────────────────────────────

    def _topup_targets(self) -> list[str]:
        """Priority claims and pinned canaries that need a parent k-rate. The priority tasks are
        the subset tasks matching ``pool._priority_substrings`` (as R70's active tasks are)."""
        needles = pool._priority_substrings()
        subset = [str(task) for task in (self.cfg.subset_tasks or [])]
        priority = [task for task in subset if any(needle in task.lower() for needle in needles)]
        canaries = [str(task) for task in (self.cfg.guard_canary_tasks or [])]
        return list(dict.fromkeys(priority + canaries))

    def _record_parent_failures(self, counts: dict[str, tuple[int, int]]) -> None:
        """Make a measured, unsolved priority task claimable on the parent.

        Canaries are not added. The subset_final job path stays put; only the
        unsolved and partial lists grow.
        """
        if self.parent_node is None:
            return
        canaries = set(self.cfg.guard_canary_tasks or [])
        ev = tree.node_search_eval(
            self.conn, campaign=self.cfg.campaign, node_id=self.parent_node.id,
        )
        if ev is None:
            return
        unsolved = list(ev.unsolved_tasks)
        partial = list(ev.partially_solved_tasks)
        changed = False
        for task, (passes, n) in counts.items():
            if n <= 0 or passes >= n or task in canaries:
                continue
            if passes == 0:
                if task not in unsolved:
                    unsolved.append(task)
                    changed = True
            elif task not in partial:
                partial.append(task)
                changed = True
        if not changed:
            return
        with tree.transaction(self.conn):
            self.conn.execute(
                "UPDATE node_evals SET unsolved_tasks_json = ?, "
                "partially_solved_tasks_json = ? WHERE id = ?",
                (json.dumps(unsolved), json.dumps(partial), ev.id),
            )

    def _ensure_parent_topup(self) -> None:
        """Draw k samples on the parent commit where a parent k-rate is missing.

        The job is stored on the parent node as a mini_eval node eval, where
        ``_parent_ksample_scores`` finds it for the claimed-win gate and the canary
        floor. A single draw is not a rate, and a missing rate is not treated as a win.
        The parent commit is evaluated in a throwaway worktree (``_parent_eval_dir``).
        """
        from .gate_units import PASS_ABOVE
        targets = self._topup_targets()
        counts: dict[str, tuple[int, int]] = {}
        missing: list[str] = []
        for task in targets:
            counted = self._parent_sample_counts(task)
            if counted is not None and counted[1] >= 2:
                counts[task] = counted
            else:
                missing.append(task)
        if not missing:
            parts = [
                f"{task} {counts[task][0]}/{counts[task][1]}"
                for task in targets if task in counts
            ]
            self.log.info(
                "parent top-up: already stored %s on %s",
                " ".join(parts), self.parent_node.id,
            )
            self._record_parent_failures(counts)
            return
        k = max(2, int(self.cfg.mini_eval_k_samples))
        sha = self.parent_node.commit_sha or ""
        if not sha:
            raise RuntimeError("parent top-up: parent commit is empty")
        self.log.info(
            "parent top-up: measuring %s at k=%d on %s commit %s",
            " ".join(missing), k, self.parent_node.id, sha[:12],
        )
        with self._parent_eval_dir(sha) as box:
            result = self._run_mini_eval(
                missing, iteration=0, _k_override=k, _job_suffix="_parent_topup", _cwd=box,
            )
        scores_of = self._job_scores(getattr(result, "job_dir", None))
        parts: list[str] = []
        rewards: dict[str, float] = {}
        solved: list[str] = []
        unsolved: list[str] = []
        n_trials = 0
        for task in missing:
            scores = scores_of.get(task) or []
            if len(scores) < k:
                raise RuntimeError(
                    f"parent top-up: {task} has {len(scores)} samples at {result.job_dir}"
                )
            passes, n = sum(1 for value in scores if value > PASS_ABOVE), len(scores)
            counts[task] = (passes, n)
            n_trials += n
            rewards[task] = passes / n
            parts.append(f"{task} {passes}/{n}")
            (solved if passes == n else unsolved).append(task)
        tree.upsert_node_eval(
            self.conn,
            campaign=self.cfg.campaign,
            node_id=self.parent_node.id,
            eval_kind="mini_eval",
            subset_label=self.cfg.subset_label,
            task_names=list(missing),
            n_trials=n_trials,
            n_errors=int(getattr(result, "n_errors", 0) or 0),
            score=(sum(rewards.values()) / len(rewards)) if rewards else 0.0,
            job_log_path=str(result.job_dir),
            solved_tasks=solved,
            unsolved_tasks=unsolved,
            task_rewards=rewards,
            source_pipeline_id=f"{self.pipeline_id}-parent-topup",
            metadata={"basis": "parent_topup", "k": k, "commit": sha},
        )
        self.log.info(
            "parent top-up: %s k=%d on %s commit %s job %s",
            " ".join(parts), k, self.parent_node.id, sha[:12], result.job_dir,
        )
        self._record_parent_failures(counts)

    def _infra_signals(self, job, tasks) -> dict[str, list[str]]:
        """``<sample dir> <kind>`` for every sample dir of ``tasks`` under ``job`` that the
        benchmark's ``classify_infra`` hook flags. A sample dir is named ``<task>`` or
        ``<task>__<suffix>`` and sits at ``job/<sample>`` or ``job/<benchmark>/<sample>``; a
        matching dir is not descended into, and nothing deeper is looked at. Display only:
        never changes a score."""
        out: dict[str, list[str]] = {str(t): [] for t in tasks}
        seen: set[str] = set()

        def match(folder: Path) -> bool:
            base = folder.name.split("__", 1)[0]
            if base not in out:
                return False
            if folder.name not in seen:
                seen.add(folder.name)
                kind = self.hooks.classify_infra(folder)
                if kind:
                    out[base].append(f"{folder.name} {kind}")
            return True

        def subdirs(folder: Path) -> list[Path]:
            return sorted(p for p in folder.iterdir() if p.is_dir())

        if not Path(job).is_dir():
            return out
        for first in subdirs(Path(job)):
            if not match(first):
                for second in subdirs(first):
                    match(second)
        return out

    def _display_signals(self, job, task: str) -> list[str]:
        """``<sample> <signal>`` for the display-only signals the benchmark puts on the
        ``sample_scores(samples=True)`` rows of ``task`` in ``job`` (R69). Shown, never a verdict."""
        try:
            rows = self.hooks.sample_scores(job, samples=True) or {}
        except Exception:  # noqa: BLE001 — display only
            return []
        return [f"{s.get('sample')} {sig}" for s in rows.get(str(task)) or [] if isinstance(s, dict)
                for sig in s.get("signals") or []]

    def _rerun_suspected_infra(self, job, tasks, *, parent_mean_of, iteration: int,
                               suffix: str) -> tuple[dict[str, list[float]], list[str]]:
        """R66: a task whose child samples are ALL 0.0 while the parent mean is at least
        ``rerun_allzero_parent_min`` is suspected infra. Its samples are re-run ONCE (same k,
        one job for all such tasks) and replaced when the re-run has a non-zero sample; an
        all-zero re-run leaves the zeros standing. The benchmark's ``classify_infra`` hits go
        to the gate record. Returns (task -> replacement scores, record lines)."""
        from .gate_units import format_mean
        threshold = self.cfg.rerun_allzero_parent_min
        if not job or threshold is None:
            return {}, []
        job_scores = self._job_scores(job)
        suspects: dict[str, tuple[list[float], float]] = {}
        for task in dict.fromkeys(str(t) for t in tasks or []):
            child = list(job_scores.get(task) or [])
            if not child or any(v > 1e-9 for v in child):
                continue
            parent = parent_mean_of(task)
            if parent is None or parent < float(threshold) - 1e-9:
                continue
            suspects[task] = (child, float(parent))
        if not suspects:
            return {}, []
        try:
            signals = self._infra_signals(job, suspects)
        except Exception as exc:  # noqa: BLE001 — display only
            self.log.warning("suspected infra: classify_infra scan failed: %s", exc)
            signals = {}
        k = max(len(child) for child, _p in suspects.values())
        try:
            rerun = self._run_mini_eval(list(suspects), iteration=iteration, _k_override=k,
                                        _job_suffix=suffix)
            rerun_scores = self._job_scores(getattr(rerun, "job_dir", None))
            if getattr(rerun, "job_dir", None):
                self.__dict__.setdefault("_gate_jobs", []).append(("child", str(rerun.job_dir)))
        except Exception as exc:  # noqa: BLE001 — the zeros stand
            self.log.warning("suspected infra re-run failed: %s", exc)
            rerun_scores = {}
        replaced: dict[str, list[float]] = {}
        lines: list[str] = []
        for task, (_child, parent) in suspects.items():
            new = list(rerun_scores.get(task) or [])
            if new and any(v > 1e-9 for v in new):
                replaced[task] = new
                result = format_mean(new)
            else:
                result = (format_mean(new) if new else "not measured") + "; zeros stand"
            found = list(signals.get(task) or [])
            line = (f"suspected infra: {task} all-zero vs parent {parent:.2f}; errors: {len(found)}; "
                    f"re-run -> {result}")
            shown = self._display_signals(job, task)
            if shown:
                line += f"; display-only signals: {', '.join(shown)}"
            self.log.info("%s", line)
            lines.append(line)
            lines += [f"  {e}" for e in found[:10]] or ["  none found"]
        return replaced, lines

    def _claimed_escalation(self, outcome, skip: set[str]) -> dict[str, list[float]]:
        """R63: the claimed tasks that decide the verdict, to escalate in the R58 batch: every
        task carrying claim_rose and, when one does, every task that dropped beyond its
        tolerance (unless R51 says even the best case cannot get it back within tolerance).
        Without a claim_rose task the verdict cannot become keep, so nothing is drawn.
        task -> parent scores."""
        extra = self._canary_escalate_k()
        if extra <= 0 or self._is_env_node():
            return {}
        from .gate_units import (
            claim_rose,
            claim_tolerance,
            escalation_unreachable,
            pass_and_partial,
        )
        mode = self._gate_tolerance()
        rose, dropped = {}, {}
        for task in self.claimed_tasks or []:
            if task in skip:
                continue
            mean = (outcome.partial_means_per_task or {}).get(task)
            if mean is None:
                mean = (outcome.pass_rates_per_task or {}).get(task)
            parent = self._parent_ksample_scores(task)[0]
            if mean is None or not parent:
                continue
            pmean = pass_and_partial(parent)[1]
            if claim_rose(mean, pmean):
                rose[task] = parent
            elif mean < pmean - claim_tolerance(parent, mode) - 1e-9:
                child = list((outcome.scores_per_task or {}).get(task) or []) or [mean]
                note = escalation_unreachable(child, parent, claim_tolerance(parent, mode),
                                              extra, parent_redrawn=len(parent) < 6)
                if note:
                    self.log.info("claimed %s %s", task, note)
                    outcome.escalation_notes[task] = note
                    continue
                dropped[task] = parent
        if not rose:
            # With no claim_rose on the raw samples the verdict is "no claim_rose" whatever the
            # drops do, so they are not drawn; recorded per task.
            for task in dropped:
                self.log.info("claimed %s escalation skipped: no claim_rose", task)
                outcome.escalation_notes[task] = "escalation skipped: no claim_rose"
            return {}
        self.log.info("claimed escalation: claim_rose %s, dropped %s", " ".join(rose) or "-",
                      " ".join(dropped) or "-")
        return {**rose, **dropped}

    def _parent_eval_dir(self, sha: str):
        """R58: a throwaway eval dir whose ``monet_code`` is a detached git worktree at ``sha``,
        so a parent-commit eval runs beside a child-commit eval of the pipeline worktree."""
        import uuid

        @contextmanager
        def ctx():
            monet = Path(self.worktree.monet_dir)
            base = Path(self.worktree.eval_dir)
            box = base.parent / f"{base.name}__parent_{sha[:8]}_{uuid.uuid4().hex[:8]}"
            box.mkdir(parents=True)
            added = subprocess.run(["git", "-C", str(monet), "worktree", "add", "--detach",
                                    str(box / "monet_code"), sha], capture_output=True, text=True,
                                   check=False)
            if added.returncode != 0:
                shutil.rmtree(box, ignore_errors=True)
                raise RuntimeError((added.stderr or "git worktree add failed").strip())
            try:
                yield box
            finally:
                subprocess.run(["git", "-C", str(monet), "worktree", "remove", "--force",
                                str(box / "monet_code")], capture_output=True, text=True, check=False)
                shutil.rmtree(box, ignore_errors=True)
                subprocess.run(["git", "-C", str(monet), "worktree", "prune"], capture_output=True,
                               check=False)
        return ctx()

    def _escalate_tripped_canaries(
        self, parent_scores_of: dict[str, list[float]], iteration: int, node_job,
    ) -> dict[str, tuple[list[float], list[float]]]:
        """R58: the escalation of every tripped task as ONE batch: a child-commit eval of all
        the tasks (x canary_escalate_k) and a parent-commit eval of those whose parent has < 6
        samples (x canary_escalate_k), started together and both awaited. Returns
        task -> pooled (parent, node) scores."""
        from concurrent.futures import ThreadPoolExecutor

        from .gate_units import format_mean
        extra = self._canary_escalate_k()
        tasks = list(parent_scores_of)
        parent_sha = self.parent_node.commit_sha if self.parent_node else None
        parent_tasks = [t for t in tasks if len(parent_scores_of[t]) < 6] if parent_sha else []
        suffix = "_canary_" + "_".join(tasks)

        def child():
            return self._run_mini_eval(tasks, iteration=iteration, _k_override=extra, _job_suffix=suffix)

        def parent():
            with self._parent_eval_dir(parent_sha) as box:
                return self._run_mini_eval(parent_tasks, iteration=iteration, _k_override=extra,
                                           _job_suffix=suffix + "_parent", _cwd=box)

        self.log.info("canary escalation batch: child %s x%d, parent %s x%d (%d samples, concurrent)",
                      " ".join(tasks), extra, " ".join(parent_tasks) or "-", extra,
                      extra * (len(tasks) + len(parent_tasks)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            fc = pool.submit(child)
            fp = pool.submit(parent) if parent_tasks else None
            drawn = fc.result()
            parent_drawn = fp.result() if fp is not None else None
        gate_jobs = self.__dict__.setdefault("_gate_jobs", [])                # R61
        if getattr(drawn, "job_dir", None):
            gate_jobs.append(("child", str(drawn.job_dir)))
        if getattr(parent_drawn, "job_dir", None):
            gate_jobs.append(("parent", str(parent_drawn.job_dir)))
        node_scores_of = self._job_scores(node_job)
        drawn_scores = self._job_scores(getattr(drawn, "job_dir", None))
        parent_drawn_scores = (self._job_scores(getattr(parent_drawn, "job_dir", None))
                               if parent_drawn is not None else {})
        out = {}
        for task in tasks:
            node_scores = list(node_scores_of.get(task) or []) + list(drawn_scores.get(task) or [])
            pooled_parent = list(parent_scores_of[task])
            if task in parent_tasks:
                pooled_parent += list(parent_drawn_scores.get(task) or [])
            self.log.info("canary escalation: %s parent %s node %s",
                          task, format_mean(pooled_parent), format_mean(node_scores))
            out[task] = (pooled_parent, node_scores)
        return out

    def _write_stage(self, name: str, body: str) -> None:
        """One stage artifact under this pipeline's directory in the run dir."""
        text = body if body.endswith("\n") else body + "\n"
        (self.pipeline_log_dir / name).write_text(text)

    def _write_gate_report(self, i: int, outcome, canary) -> None:
        """``iter_<i>_gate.txt``: per task, the child and parent mean (pass count in
        parentheses), the escalation notes (R51/R63) and the R66 re-run lines. Never stops the
        gate."""
        from .gate_units import format_mean, format_rate
        try:
            lines = [
                f"mini_eval_job: {outcome.mini_eval_job_dir}",
                f"canary_passed: {outcome.canary_passed}",
                "metric: per-task mean score (R29); pass count in parentheses, reporting only",
            ]
            tasks = list(dict.fromkeys(list(self.claimed_tasks) + list(canary or [])))
            rates = outcome.pass_rates_per_task or {}
            for task in tasks:
                child = rates.get(task)
                child_mean = (outcome.partial_means_per_task or {}).get(task)
                try:
                    parent, parent_mean, source = self._parent_ksample_pass_rate(task)
                    parent_scores = self._parent_ksample_scores(task)[0]
                except Exception as exc:  # noqa: BLE001 — the report must still land
                    parent, parent_mean, source = None, None, f"error {exc}"
                    parent_scores = []
                if task in self.claimed_tasks and task in (canary or []):
                    role = "claimed+canary"
                elif task in self.claimed_tasks:
                    role = "claimed"
                elif task in self._unclaimed_active():
                    role = "active-unclaimed"                             # R70
                else:
                    role = "canary"
                note = (outcome.escalation_notes or {}).get(task)
                if note:
                    lines.append(f"{task} {note}")                        # R51
                raw = (outcome.escalation_raw or {}).get(task)
                if raw:                                                   # R63: raw before pooled
                    lines.append(f"{task} escalated: raw child {format_mean(raw[0])} "
                                 f"parent {format_mean(raw[1])}")
                lines.append(
                    f"{task} role={role} child {format_mean((outcome.scores_per_task or {}).get(task))} "
                    f"parent {format_mean(parent_scores)} "
                    f"child_mean={format_rate(child_mean)} parent_mean={format_rate(parent_mean)} "
                    f"child_rate={format_rate(child)} parent_k_rate={format_rate(parent)} "
                    f"source={source}"
                )
            # R61: the extra child / parent jobs the gate pooled (R58 escalation, R66 re-run),
            # what gate_recompute reads back.
            lines += [f"job {side} {path}" for side, path in self.__dict__.get("_gate_jobs") or []]
            lines += self._suspicious_zero_lines(outcome.mini_eval_job_dir, tasks)   # R62
            lines += list(self.__dict__.get("_suspect_lines") or [])          # R66
            self._write_stage(f"iter_{i}_gate.txt", "\n".join(lines))
        except Exception as exc:  # noqa: BLE001
            self.log.warning("gate record not written: %s", exc)

    #: R62: a 0.0 sample of a task whose parent mean is at least this is listed.
    SUSPICIOUS_PARENT_MEAN = 0.8

    def _suspicious_zero_lines(self, job, tasks) -> list[str]:
        """R62: the suspicious-zeros table of the mini-eval job: every 0.0 sample of ``tasks``
        whose parent mean is >= 0.8, with the benchmark's ``classify_infra`` verdict for its
        sample dir (``_infra_signals``), else "unexplained zero". The rows are kept for
        TASKS.json. Report only: never stops the gate record, never changes a score."""
        from .gate_units import pass_and_partial
        self._zero_rows = []
        if not job:
            return []
        try:
            samples = self.hooks.sample_scores(job, samples=True) or {}
            rows = []
            for task in dict.fromkeys(str(t) for t in tasks or []):
                zeros = [s for s in samples.get(task) or [] if isinstance(s, dict) and not s.get("void")
                         and s.get("score") is not None and float(s["score"]) <= 1e-9]
                if not zeros:
                    continue
                parent = self._parent_ksample_scores(task)[0]
                parent_mean = pass_and_partial(parent)[1] if parent else None
                if parent_mean is None or parent_mean < self.SUSPICIOUS_PARENT_MEAN:
                    continue
                kinds = {}
                for entry in self._infra_signals(job, [task]).get(task) or []:
                    name, _, kind = entry.partition(" ")
                    kinds[name] = kind
                for s in zeros:
                    sample = str(s.get("sample") or "?")
                    kind = kinds.get(sample)
                    signals = [str(x) for x in s.get("signals") or []]          # display only
                    rows.append({"task": task, "sample": sample, "parent_mean": round(float(parent_mean), 3),
                                 "verdict": f"infra: {kind}" if kind else "unexplained zero",
                                 **({"signals": signals} if signals else {})})
            self._zero_rows = rows
            if not rows:
                out = ["suspicious zeros: none"]
            else:
                out = [(f"suspicious zeros: {len(rows)} (0.0 on a task with parent mean >= "
                        f"{self.SUSPICIOUS_PARENT_MEAN})")]
                out += [f"zero {r['sample']} parent_mean={r['parent_mean']:.2f} -> {r['verdict']}"
                        + "".join(f" [{k} (display only)]" for k in r.get("signals") or [])
                        for r in rows]
        except Exception as exc:  # noqa: BLE001 — report only
            out = [f"suspicious zeros: not computed ({type(exc).__name__}: {exc})"]
        for line in out:
            self.log.info("[gate] %s", line)
        return out

    def _qd_accept_as_specialist(self, outcome: "IterationOutcome") -> bool:
        """QD (DARWINX_GATE_QD_ARCHIVE): keep a variant that CRACKS a claimed task the
        parent never solved — even if a regression-guard canary tripped — as a
        lossy specialist for the merge archive. The bar is deliberately low:
        strictly above ``_qd_solved_threshold()`` (default 0.0 => any seed passed)
        AND the parent had not already solved it. Archiving is safe (archived is
        excluded from best/tip and exploit-selection), so a spurious specialist
        costs only a merge attempt while missing a real one forecloses the only
        path off the plateau — hence archive liberally; merge-time confirmation is
        the stricter gate. Fires only when the normal gate would otherwise revert."""
        if not _qd_archive_on():
            return False
        if self.cfg.pipeline_kind == "regression_resolve":
            return False
        rates = outcome.pass_rates_per_task or {}
        claimed = set(self.claimed_tasks or [])
        thr = _qd_solved_threshold()
        parent_solved = set(self.parent_node.solved_tasks or []) if self.parent_node else set()
        newly_solved = [
            t for t in claimed
            if rates.get(t, 0.0) > thr and t not in parent_solved
        ]
        if not newly_solved:
            return False
        self.log.info(
            "QD specialist: newly solved claimed task(s) %s despite canary "
            "regression %s — keeping (not reverting) for the merge archive",
            sorted(newly_solved), outcome.failed_canary_tasks,
        )
        return True

    def _resolver_final_accepts(
        self,
        *,
        score_improved: bool,
        improved_tasks: list[str],
        regressed_tasks: list[str],
    ) -> tuple[bool, int]:
        net_gain = len(improved_tasks) - len(regressed_tasks)
        if self.cfg.pipeline_kind != "regression_resolve":
            return score_improved, net_gain
        return (
            score_improved and net_gain >= self.cfg.resolver_final_min_net_gain,
            net_gain,
        )

    def _archive_mini_eval_result(self, job_dir: Path, iteration: int) -> Path:
        """Copy mini-eval artifacts under the campaign report dir.

        Later iteration prompts point at this archive as a Harbor job dir and
        instruct the worker to read trial transcripts, verifier output, and
        trial logs. Keep the full mini-eval job tree so those paths remain
        valid after the temporary worktree is cleaned up.
        """
        if not self.child_node:
            return job_dir
        result = job_dir / "result.json"
        if not result.is_file():
            return job_dir
        dest = (
            tree.node_dir(self.cfg.reports_root, self.cfg.campaign, self.child_node.id)
            / "evals"
            / f"mini_iter_{iteration}_{self.pipeline_id}"
        )
        try:
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(job_dir, dest, symlinks=True)
            meta = {
                "source_job_dir": str(job_dir),
                "pipeline_id": self.pipeline_id,
                "iteration": iteration,
            }
            (dest / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
            return dest
        except OSError:
            self.log.warning("could not archive mini-eval result %s", job_dir, exc_info=True)
            return job_dir

    def _run_iteration(self, i: int) -> IterationOutcome:
        assert self.worktree and self.child_node
        outcome = IterationOutcome(iteration=i)
        self._persist_iteration_outcome(outcome, stage="analyze", outcome_name="running")

        # Snapshot HEAD so we can revert this iteration's commits if needed.
        pre_iter_sha = worktree.head_sha(self.worktree.monet_dir)

        # Locate input logs for the analyze prompt.
        input_logs = self._iteration_input_logs(i)

        # ─── Step 1: Analyze (read-only) ────────────────────────────
        if self._lineage_files_on():
            # Per-iteration lineage-file state (R25/R27); the SEEN queue spans the pipeline.
            self._seen_tamper = False
            self._seen_gaps = []
        if self._heldout_check_on() and self._stop_for_heldout(i, outcome):
            return outcome
        if self.cfg.proposer_sandbox:
            self._pre_iter_sha = pre_iter_sha                         # _rollback_proposer_tree
            self._lineage_tamper = set()                              # _restore_lineage_files
            if self._stop_for_missing_instruction(i, outcome):
                return outcome
        if self.cfg.near_miss_repair and i == 1:
            self._setup_repair_child()                               # R52: before analyze
        if self.cfg.lineage_history:
            self._compute_lineage_history(i)                          # R44: before analyze
        if self._hook_on("edit_lint"):
            self._inherited_lint = self._inherited_lint_hits()       # R40: before analyze
        analyze_prompt = self._render_analyze_prompt(i, input_logs)
        if self.cfg.teacher_corpus and self._stop_for_teacher_block(i, outcome):
            return outcome
        self._save_prompt(i, "analyze", analyze_prompt)
        if self.cfg.proposer_sandbox:
            analyze, breach = self._run_proposer(
                i, "analyze", analyze_prompt,
                plan_mode=True, timeout_s=self.cfg.analyze_timeout_s,
                log_name=f"iter_{i}_analyze.log",
            )
        else:
            analyze = meta_agent.run(
                analyze_prompt,
                workspace=self.worktree.eval_dir,
                log_path=self.cursor_log_dir / f"iter_{i}_analyze.log",
                model=self.cfg.meta_model,
                plan_mode=True,
                timeout_s=self.cfg.analyze_timeout_s,
                reasoning_effort=self.cfg.meta_effort,
            )
        if self._trace_stats_on():
            self._write_trace_stats(i, analyze_prompt, analyze)
        if self._lineage_files_on():
            self._note_seen_prompt()
        if self.cfg.proposer_sandbox and self._stop_for_sandbox(i, outcome, breach):
            return outcome
        if analyze.error:
            self._effort_append(
                f"### Iteration {i}\n\n**analyze failed**: {analyze.error}\n"
            )
            outcome.reason = f"analyze failed: {analyze.error}"
            if _is_proposer_transport_failure(analyze):
                self._transport_failures += 1
                self.log.error(
                    "analyze could not REACH the proposer's model (%s). This is a "
                    "transport fault, not a weak proposal: consecutive=%d",
                    analyze.error, self._transport_failures,
                )
            else:
                self._transport_failures = 0
            self._persist_iteration_outcome(
                outcome, stage="analyze", outcome_name="analyze_failed",
            )
            return outcome
        if self._trace_stats_on() and self._stop_for_trace_stats(i, outcome):
            return outcome

        plan_path = self.prompts_dir_path / f"iter_{i}_plan.md"
        plan_text = analyze.text or ""
        plan_path.write_text(plan_text or "_(empty plan)_\n")
        self.log.info("plan written: %s (%d chars)", plan_path, len(plan_text))

        # Sanity-check the plan before handing it off to the implement step.
        # A short / header-less plan typically means cursor-agent emitted the
        # plan body via the CreatePlan tool with a placeholder, never wrote a
        # final assistant text, and the wrapper had nothing real to extract.
        # See cursor_agent._select_final_text for the channel priority.
        if not _looks_like_real_plan(plan_text):
            preview = plan_text.strip().replace("\n", " ")[:200]
            reasons = ", ".join(_invalid_plan_reasons(plan_text))
            msg = (
                f"analyze produced no usable plan ({len(plan_text)} chars, "
                f"{reasons}); preview: {preview!r}"
            )
            self.log.warning("%s", msg)
            self._effort_append(f"### Iteration {i}\n\n**analyze failed**: {msg}\n")
            outcome.reason = f"analyze failed: {msg}"
            # An empty result with no error is the other face of a dead
            # transport: the CLI exited 0 having written nothing, which is what
            # a killed proxy looked like for eight consecutive iterations.
            if not plan_text.strip():
                self._transport_failures += 1
                self.log.error(
                    "analyze returned NOTHING (0 chars). Treating as a transport "
                    "fault: consecutive=%d", self._transport_failures,
                )
            else:
                self._transport_failures = 0
            self._persist_iteration_outcome(
                outcome, stage="analyze", outcome_name="analyze_failed",
            )
            return outcome

        # ─── Step 2: Implement ────────────────────────────────────
        self._persist_iteration_outcome(outcome, stage="implement", outcome_name="running")
        implement_prompt = self._render_implement_prompt(i, plan_path, plan_text)
        self._save_prompt(i, "implement", implement_prompt)
        implement_log_path = self.cursor_log_dir / f"iter_{i}_implement.log"
        if self.cfg.proposer_sandbox:
            implement, breach = self._run_proposer(
                i, "implement", implement_prompt,
                plan_mode=False, timeout_s=self.cfg.implement_timeout_s,
                log_name=implement_log_path.name,
            )
            if implement is not None:
                self._record_implement_output(i, implement, retry=False)
            if self._stop_for_sandbox(i, outcome, breach):
                return outcome
        else:
            implement = meta_agent.run(
                implement_prompt,
                workspace=self.worktree.eval_dir,
                log_path=implement_log_path,
                model=self.cfg.meta_model,
                plan_mode=False,
                timeout_s=self.cfg.implement_timeout_s,
                reasoning_effort=self.cfg.meta_effort,
            )
        if implement.error:
            self._effort_append(
                f"### Iteration {i}\n\n**implement failed**: {implement.error}\n"
            )
            outcome.reason = f"implement failed: {implement.error}"
            if self.cfg.gate_basis == "task_mean":
                self._write_files_written(i, pre_iter_sha)
            self._persist_iteration_outcome(
                outcome, stage="implement", outcome_name="implement_failed",
            )
            return outcome
        if self._hook_on("related_apps"):
            gap = [] if self.__dict__.get("_skill_implement_sent_back") or self._is_lane_node() \
                else self._skill_coverage_gap()
            if gap:                                     # R10: one send-back (related_apps hook only)
                self._skill_implement_sent_back = True
                note = self._format_missing_skills(gap)
                self.log.info("skill coverage send-back once: %s", note.replace("\n", " | "))
                retry_prompt = implement_prompt + "\n\n" + note
                self._save_prompt(i, "implement_retry", retry_prompt)
                if self.cfg.proposer_sandbox:
                    implement, breach = self._run_proposer(
                        i, "implement_retry", retry_prompt,
                        plan_mode=False, timeout_s=self.cfg.implement_timeout_s,
                        log_name=f"iter_{i}_implement_retry.log",
                    )
                    if implement is not None:
                        self._record_implement_output(i, implement, retry=True)
                    if self._stop_for_sandbox(i, outcome, breach):
                        return outcome
                else:
                    implement = meta_agent.run(
                        retry_prompt,
                        workspace=self.worktree.eval_dir,
                        log_path=self.cursor_log_dir / f"iter_{i}_implement_retry.log",
                        model=self.cfg.meta_model,
                        plan_mode=False,
                        timeout_s=self.cfg.implement_timeout_s,
                        reasoning_effort=self.cfg.meta_effort,
                    )
                if implement.error:
                    self._effort_append(f"### Iteration {i}\n\n**implement failed**: {implement.error}\n")
                    outcome.reason = f"implement failed: {implement.error}"
                    if self.cfg.gate_basis == "task_mean":
                        self._write_files_written(i, pre_iter_sha)
                    self._persist_iteration_outcome(outcome, stage="implement", outcome_name="implement_failed")
                    return outcome

        # ─── Step 3: Review + test + commit ─────────────────────────
        self._persist_iteration_outcome(outcome, stage="review", outcome_name="running")
        if self.cfg.proposer_sandbox:
            if self._sandboxed_review(i, outcome, pre_iter_sha):
                return outcome
        else:
            review_prompt = self._render_review_prompt(i, pre_iter_sha)
            self._save_prompt(i, "review", review_prompt)
            review_started = time.monotonic()
            review = meta_agent.run(
                review_prompt,
                workspace=self.worktree.eval_dir,
                log_path=self.cursor_log_dir / f"iter_{i}_review.log",
                model=self.cfg.meta_model,
                plan_mode=False,
                timeout_s=self.cfg.review_timeout_s,
                reasoning_effort=self.cfg.meta_effort,
            )
            outcome.review_duration_ms = int((time.monotonic() - review_started) * 1000)
            outcome.review_error = review.error
            if review.error:
                self.log.warning("review reported error: %s (continuing)", review.error)
            self.log.info(
                "review finished in %.1fs (timeout=%s, error=%s)",
                outcome.review_duration_ms / 1000,
                outcome.review_timed_out,
                review.error or "none",
            )

        # Did the agent commit anything?
        if self.cfg.lineage_history and not self._is_lane_node():
            self._write_skill_disclosure(pre_iter_sha)                # PROVENANCE.json sidecars
        if self._lineage_files_on():
            if worktree.commits_since(self.worktree.monet_dir, pre_iter_sha):
                self._write_seen(pre_iter_sha)                        # R25: commits SEEN/HELDOUT
        new_shas = worktree.commits_since(self.worktree.monet_dir, pre_iter_sha)
        outcome.committed_shas = new_shas
        if self.cfg.gate_basis == "task_mean":
            self._write_files_written(i, pre_iter_sha)
        if not new_shas:
            self._effort_append(
                f"### Iteration {i}\n\n"
                f"**no-op iteration**: no commits added.\n"
                f"{_review_summary_md(outcome, produced_commit=False)}"
            )
            outcome.reason = "no commits"
            self._persist_iteration_outcome(
                outcome, stage="review", outcome_name="no_commits",
            )
            return outcome

        # ─── Layer 2 guard: static diff scan ────────────────────────
        # Assigned unconditionally so the Layer-3 canary picker (below) works even
        # when the generalization guard is disabled (--no-generalization-guard).
        diff_text: str | None = None
        if self.cfg.guard_enabled:
            diff_text = worktree.diff_against(self.worktree.monet_dir, pre_iter_sha)
            if self._lineage_files_on():
                # R37(5): SEEN.json, HELDOUT.json and PROVENANCE sidecars are the pipeline's
                # (task ids are their content); the diff scans and scope checks skip them.
                from .lineage_files import drop_files
                _lf = self._lineage_files()
                diff_text = drop_files(diff_text, lambda path: not _lf.is_bookkeeping(path))
            test_outputs = self._read_test_outputs(input_logs)
            violations = generalization.scan_diff(
                diff_text,
                claimed_tasks=self.claimed_tasks,
                test_outputs=test_outputs,
                task_id_match=self.cfg.task_id_match,
            )
            if self._is_lane_node():
                violations = violations + self._lane_scope_violations(diff_text or "")
            # Additive-scope constraint: reject destructive (non-additive) diffs
            # that rewrite the shared core, so the iteration reverts and the next
            # one is steered toward additive, isolated changes (see
            # generalization.scan_diff_locality / v5 regression evidence).
            #
            # A PRUNE node is exempt: its whole purpose is a deletion-dominated
            # diff, so the locality scan would reject every prune before it was
            # ever evaluated. The anti-overfitting scan above and the anti-cheat
            # scan below still apply -- a prune may remove accumulated code, but it
            # may not weaken a test or special-case a task name.
            # CONSOLIDATE is exempt for the same reason as PRUNE, plus one more:
            # its diff is a rewrite, so the locality scan's deletion budget would
            # reject the very shape of change it exists to make.
            if _additive_scope_on() and not self._subtractive():
                violations = violations + generalization.scan_diff_locality(
                    diff_text, max_deletions=_additive_max_deletions(),
                )
            # Always-on ANTI-CHEAT scan (eval/test-file tampering, weakened
            # assertions, hard-coded answers). (legitimacy audit 2026-07-02)
            try:
                from gate.anti_cheat import scan_diff_for_eval_tampering
                cheat = scan_diff_for_eval_tampering(diff_text)
                if cheat:
                    violations = violations + [f"anti-cheat: {c}" for c in cheat]
            except Exception:  # noqa: BLE001
                pass
            # Benchmark edit lint (R17/R39): joins Layer 2 only when the hook returns findings.
            if self._hook_on("edit_lint"):
                lint = self._record_edit_lint(i, diff_text, self._hook_edit_lint(diff_text))
                if lint:
                    violations = violations + lint
            if self._lineage_files_on():
                seen_reasons, seen_details = self._seen_lint()
                violations = violations + seen_reasons
                for line in seen_details:
                    self.log.info("lineage files: %s", line)
            outcome.guard_violations = violations
            if self.cfg.gate_basis == "task_mean":
                self._write_layer2_report(i, violations)
            if violations:
                self.guard_violated_ever = True
                worktree.reset_to(self.worktree.monet_dir, pre_iter_sha)
                outcome.reverted = True
                outcome.reason = f"guard tripped (Layer 2): {len(violations)} violations"
                self._effort_append(
                    f"### Iteration {i}\n\n"
                    f"{_review_summary_md(outcome, produced_commit=True)}"
                    f"**Generalization-guard rejected** (Layer 2, static scan) — "
                    f"{len(violations)} violation(s); reverted commits {new_shas}.\n\n"
                    + generalization.format_violations_for_prompt(violations) + "\n"
                )
                if self.cfg.guard_strict:
                    outcome.reason += " (--generalization-strict: fatal)"
                    raise RuntimeError(outcome.reason)
                self._persist_iteration_outcome(
                    outcome, stage="guard", outcome_name="reverted_layer2",
                    reverted_shas=new_shas,
                )
                if self.cfg.lineage_history:
                    self._stamp_campaign_record()
                if self._hook_on("after_eval"):
                    self._after_eval("adjudicated")
                return outcome

        # ─── Mini-eval (Layer 3 canary) ────────────────────────────
        canary = self._pick_guard_canaries(i, diff_text)
        outcome.canary_tasks = canary
        outcome.preservation_tasks = canary
        mini_tasks = list(dict.fromkeys(self.claimed_tasks + canary))
        self._persist_iteration_outcome(
            outcome, stage="mini_eval", outcome_name="running",
        )
        try:
            with self._heartbeat_during_eval(f"iteration {i} mini-eval"):
                mini = self._run_mini_eval_screened(mini_tasks, iteration=i)
            outcome.mini_eval_job_dir = self._archive_mini_eval_result(mini.job_dir, i)
            if self._hook_on("after_eval"):
                self._after_eval("mini_eval", outcome.mini_eval_job_dir, canary_tasks=list(canary))
            outcome.mini_eval_score = mini.score
            outcome.mini_eval_n_trials = mini.n_trials
            outcome.mini_eval_n_errors = mini.n_errors
        except eval_runner.EvalInfrastructureError as e:
            worktree.reset_to(self.worktree.monet_dir, pre_iter_sha)
            outcome.reverted = True
            outcome.reason = f"mini-eval infrastructure failure: {e}"
            outcome.mini_eval_job_dir = self._archive_mini_eval_result(e.job_dir, i)
            self.log.warning("%s; reverted commits %s", outcome.reason, new_shas)
            self._effort_append(
                f"### Iteration {i}\n\n"
                f"{_review_summary_md(outcome, produced_commit=True)}"
                f"**mini-eval infrastructure failure** — score ignored; "
                f"reverted unvalidated commits {new_shas}. Job: {e.job_dir}\n"
            )
            self._persist_iteration_outcome(
                outcome, stage="mini_eval", outcome_name="mini_eval_infra_failed",
                reverted_shas=new_shas,
            )
            return outcome
        except Exception as e:
            self.log.warning("mini-eval failed: %s", e)
            outcome.reason = f"mini-eval failed: {e}"
            self._persist_iteration_outcome(
                outcome, stage="mini_eval", outcome_name="mini_eval_failed",
            )
            return outcome

        outcome.rewards_per_task = dict(mini.task_rewards)
        outcome.pass_rates_per_task = dict(
            getattr(mini, "task_pass_rates", None) or mini.task_rewards
        )
        if self.cfg.gate_basis == "task_mean":
            self._attach_task_mean_scores(outcome, mini)

        # Sticky canary: any parent-solved-not-claimed task that mini-eval
        # showed broken in this iteration becomes a canary for every
        # subsequent iteration of this pipeline. No-op for non-resolver
        # pipelines. Done before the Layer-3 canary check so the *next*
        # iteration's `_pick_guard_canaries` sees the new sticky entries
        # even if this iteration is about to be reverted.
        self._update_sticky_canary(i, outcome.rewards_per_task)

        # Layer 3: did the canary regress?
        # A canary counts as REGRESSED only if it actually ran and genuinely
        # failed (present in rewards_per_task with reward < 1.0). A canary that
        # is ABSENT from the rewards map was dropped by transient-infra
        # absorption (a tunnel/gateway blip → 'fetch failed'); treating that as
        # a regression would FALSE-REVERT a real improvement. So we only fault
        # present-and-failed canaries, never infra-blipped (absent) ones.
        # Fractional regression detection (when the fractional gate is on): a
        # guard regressed only if its pass-RATE dropped materially below the
        # parent baseline (~1.0, since guards are parent-passing tasks). The hard
        # margin is the FALLBACK noise-floor only — the reasoned GATE judges
        # regression from the fractional rates + sample counts + context. Legacy
        # binary path (gate off) keeps the strict rpt<1.0 behavior.
        if self.cfg.gate_basis == "task_mean":
            # R29: a canary fails when its child mean falls below the parent's k-sample
            # mean minus the margin (with R66 re-runs, R51/R58/R63 escalation inside).
            outcome.failed_canary_tasks = self._task_mean_failed_canaries(outcome, canary, i)
        elif _fractional_gate_on():
            prt = outcome.pass_rates_per_task
            _floor = 1.0 - _regression_margin()
            outcome.failed_canary_tasks = [
                c for c in canary if c in prt and prt[c] < _floor
            ]
        else:
            rpt = outcome.rewards_per_task
            outcome.failed_canary_tasks = [
                c for c in canary if c in rpt and rpt[c] < 1.0
            ]
        canary_passed = not outcome.failed_canary_tasks
        # After both branches, so the veto ledger sees every guard failure
        # regardless of which gate computed it.
        self._record_guard_veto(outcome.failed_canary_tasks)
        outcome.canary_passed = canary_passed
        outcome.mini_eval_net_gain = self._mini_eval_net_gain(outcome)
        if self.cfg.gate_basis == "task_mean":
            self._write_gate_report(i, outcome, canary)
        if self.cfg.lineage_history:
            self._write_tasks_report()                                  # R44 B
        resolver_stats = self._resolver_mini_eval_stats(outcome)

        _gate_rejects = self.cfg.guard_enabled and not self._mini_eval_accepts(outcome)
        if self.cfg.env_rate and _gate_rejects and self.__dict__.get("_env_gate_error"):
            # Env node whose repro could not run: keep the commit, leave the node unevaluated.
            self._gate_error = self._env_gate_error
            self._gate_error_shas = list(new_shas)
            outcome.reverted = False
            outcome.reason = self._env_gate_error
            self.log.info("%s; commit preserved %s", outcome.reason, new_shas[:1])
            self._persist_iteration_outcome(
                outcome, stage="mini_eval", outcome_name="gate_error", reverted_shas=[],
            )
            return outcome
        if _gate_rejects and not self._qd_accept_as_specialist(outcome):
            worktree.reset_to(self.worktree.monet_dir, pre_iter_sha)
            outcome.reverted = True
            if self.cfg.pipeline_kind == "regression_resolve":
                outcome.reason = self._resolver_mini_eval_rejection_reason(
                    outcome, resolver_stats,
                )
            else:
                # The Layer 3 gate is _mini_eval_accepts, which is the reasoned
                # verdict when that is enabled and only falls back to the canary
                # screen otherwise. Reporting every rejection as a canary
                # regression printed "canary regressed: []" for verdict
                # rejections, which is what made mini_smoke_0801b's failure mode
                # unreadable: 8 reverts that all looked like flaky canaries.
                if outcome.failed_canary_tasks:
                    outcome.reason = (
                        f"guard tripped (Layer 3): canary regressed: "
                        f"{outcome.failed_canary_tasks}"
                    )
                else:
                    outcome.reason = (
                        "guard tripped (Layer 3): reasoned verdict rejected the "
                        "change (no canary regressed)"
                    )
            self.guard_violated_ever = True
            self._effort_append(
                f"### Iteration {i}\n\n"
                f"{_review_summary_md(outcome, produced_commit=True)}"
                f"**Generalization-guard rejected** (Layer 3, canary regression) — "
                f"failed canaries {outcome.failed_canary_tasks} "
                f"(all canaries: {canary}); "
                f"{self._resolver_mini_eval_stats_summary(resolver_stats)}; "
                f"reverted commits {new_shas}.\n"
            )
            self._persist_iteration_outcome(
                outcome, stage="mini_eval", outcome_name="reverted_layer3",
                reverted_shas=new_shas,
            )
            return outcome

        # ─── Bookkeeping for a kept iteration ──────────────────────
        outcome.reason = "kept"
        _progress_line = ""
        if _progress_signal_on() and outcome.pass_rates_per_task:
            _progress_line = (
                f"- claimed-task pass-rates (graded, k-sample — aim to RAISE "
                f"these toward 1.0 next iteration): "
                f"{ {t: round(outcome.pass_rates_per_task.get(t, 0.0), 2) for t in self.claimed_tasks} }\n"
            )
        self._effort_append(
            f"### Iteration {i}\n\n"
            f"{_review_summary_md(outcome, produced_commit=True)}"
            f"- commits: {new_shas}\n"
            f"- mini-eval: {mini.job_dir}\n"
            f"- mini-eval score: {outcome.mini_eval_score}\n"
            f"- claimed-task rewards: "
            f"{ {t: outcome.rewards_per_task.get(t, 0.0) for t in self.claimed_tasks} }\n"
            f"{_progress_line}"
            f"- canary: {canary} (passed: {canary_passed}; "
            f"failed: {outcome.failed_canary_tasks}; "
            f"{self._resolver_mini_eval_stats_summary(resolver_stats)})\n"
        )
        # Persist the freshly-kept commits on this node. `new_shas` came
        # from `worktree.commits_since(monet_dir, pre_iter_sha)`, which lists
        # them newest → oldest; we reverse so commits_json stays chronological
        # (matches `git log <parent>..HEAD --reverse`). `append_commits`
        # also bumps `commit_sha` to the new tail in the same transaction.
        tree.append_commits(self.conn, self.child_node.id, list(reversed(new_shas)))
        # Refresh the in-memory child_node so subsequent reads of
        # `self.child_node.commits` (notably `_apply_picked_commit` after
        # the loop ends) see the freshly-appended SHAs. Without this,
        # the cached `commits=[]` from `_create_child_node` made the
        # picker's defensive `else: new_commits = current` branch fire
        # in `_apply_picked_commit`, which then wrote `commits_json=[]`
        # back to the DB and caused `_finalize` to log "no kept
        # iterations" and skip the final eval / PR / learnings even
        # when the agent had successfully resolved every claimed task.
        self.child_node = tree.get_node(self.conn, self.child_node.id)
        self._persist_iteration_outcome(
            outcome, stage="mini_eval", outcome_name="kept",
        )
        return outcome

    # ── automatic guard-reliability tracking (opt-in) ───────────────────────
    # The manual DARWINX_GATE_GUARD_EXCLUDE_TASKS list below fixed the observed case,
    # but it needed a human to notice. This does the same job from evidence: a
    # task that vetoes many DIFFERENT candidates is far more likely to be
    # unreliable than to be genuinely broken by all of them, because those
    # candidates have unrelated diffs. Default OFF -- a guard that stops guarding
    # is a real loss of safety, so this only runs when explicitly enabled.

    def _guard_veto_path(self):
        return self.campaign_dir / "guard_reliability.json"

    def _record_guard_veto(self, failed_guards) -> None:
        """Note which pipelines each guard task has vetoed. Never raises."""
        if not failed_guards or not _guard_autoexclude_on():
            return
        try:
            import json as _json
            path = self._guard_veto_path()
            data = _json.loads(path.read_text()) if path.is_file() else {}
            for task in failed_guards:
                seen = set(data.get(task, []))
                seen.add(str(self.pipeline_id))
                data[task] = sorted(seen)
            path.write_text(_json.dumps(data, indent=1))
        except Exception as exc:  # noqa: BLE001
            self.log.debug("guard veto record skipped: %s", exc)

    def _unreliable_guards(self) -> set[str]:
        """Guard tasks that have vetoed enough DISTINCT pipelines to be suspect."""
        if not _guard_autoexclude_on():
            return set()
        try:
            import json as _json
            path = self._guard_veto_path()
            if not path.is_file():
                return set()
            data = _json.loads(path.read_text())
            need = _guard_autoexclude_threshold()
            return {t for t, pipes in data.items() if len(set(pipes)) >= need}
        except Exception:
            return set()

    @staticmethod
    def _guard_excluded_tasks() -> set[str]:
        """Tasks barred from the regression-guard pool (DARWINX_GATE_GUARD_EXCLUDE_TASKS).

        A guard works by assuming the parent's PASS on that task is reproducible,
        so that a child failing it is evidence of a regression. For a task whose
        true pass-rate is well under 1.0 that assumption is false, and the guard
        manufactures a regression for every candidate regardless of its diff.

        Observed directly on the dev campaign: one task fell 1.0 -> 0.0 under nine
        unrelated candidates -- a six-line prompt removal, a config deletion and a
        77-line loop rewrite alike -- which rejected every behaviour-preserving
        candidate the run produced. Such a task is still worth SCORING; it is only
        unfit to be the instrument that vetoes other work.
        """
        raw = os.environ.get("DARWINX_GATE_GUARD_EXCLUDE_TASKS", "")
        return {t.strip() for t in raw.split(",") if t.strip()}

    def _pick_guard_canaries(self, iteration: int, diff_text: str | None = None) -> list[str]:
        if not self.cfg.guard_enabled or self.cfg.guard_canary_count <= 0:
            return []
        if self.cfg.pipeline_kind == "regression_resolve" and self.parent_node:
            preserved = self._regression_preservation_tasks(iteration)
            sticky = list(self._sticky_canary.keys())
            if preserved or sticky:
                # Sticky tasks are always included so a once-broken
                # parent-solved task stays guarded for the rest of the loop.
                # Order: sticky first (most-evidence preservation risks),
                # then the freshly picked preservation set.
                return list(dict.fromkeys(sticky + preserved))
        # Evolve path: honor DARWINX_EVAL_GUARD_COUNT to WIDEN the regression panel
        # beyond the legacy 3 guards (~3.5% coverage of the ~84 non-claimed
        # tasks, far too thin to catch broad/partial regressions). The picker is
        # already domain-stratified for k>1.
        if self.cfg.guard_canary_tasks:
            pinned = [
                task for task in (self.cfg.guard_canary_tasks or [])
                if task and task not in set(self.claimed_tasks)
            ]
            if pinned:
                # guard_canary_tasks: a fixed canary panel (claimed tasks left out), capped at the
                # guard count. R70 (claim_active_failing_only) adds the unclaimed active tasks to it.
                eff_k = _guard_count(default=self.cfg.guard_canary_count)
                chosen = pinned[:eff_k] if eff_k else []
                self.log.info("guard canaries pinned: %s", chosen)
                unclaimed = [t for t in self._unclaimed_active() if t not in chosen]
                if unclaimed:                 # R70: gated as canary rows (the canary floor)
                    self.log.info("active tasks not claimed (no-drop rows): %s", unclaimed)
                return chosen + unclaimed
        eff_k = _guard_count(default=self.cfg.guard_canary_count)
        # Hybrid guard selection: target the claimed cluster's siblings (most
        # collateral-likely) + domain-spread; broaden to pure spread when the
        # edit touches a global/behavioral monet file (from the iteration diff).
        changed_files = (
            generalization._changed_files_from_diff(diff_text) if diff_text else None
        )
        excluded = self._guard_excluded_tasks() | self._unreliable_guards()
        pool = [t for t in self.passing_for_canary if t not in excluded]
        if excluded and len(pool) != len(self.passing_for_canary):
            self.log.info(
                "guard pool: excluded %d unreliable task(s) -> %d candidates",
                len(self.passing_for_canary) - len(pool), len(pool),
            )
        return generalization.pick_canary_tasks(
            passing_tasks=pool,
            claimed_tasks=self.claimed_tasks,
            k=eff_k,
            rng_seed=f"{self.pipeline_id}:{iteration}",
            changed_files=changed_files,
        )

    def _resolver_canary_target_count(self, parent_solved_count: int) -> int:
        """How many preservation canaries should one resolver iteration check?

        Resolution order:
          1. `--resolver-preservation-canary-count` (>0) — explicit operator
             override.
          2. `--generalization-canary` (>1) — operator bumped the global
             canary count above the default of 1; reuse it.
          3. Auto: `min(RESOLVER_AUTO_CANARY_FULL_SUITE, ceil(parent_solved/3))`
             — much larger than the evolve default of 1 because the resolver's
             explicit goal is "no new regressions vs parent".
        """
        explicit = self.cfg.resolver_preservation_canary_count
        if explicit and explicit > 0:
            return explicit
        if self.cfg.guard_canary_count and self.cfg.guard_canary_count > 1:
            return self.cfg.guard_canary_count
        if parent_solved_count <= 0:
            return 0
        return min(
            RESOLVER_AUTO_CANARY_FULL_SUITE,
            max(1, (parent_solved_count + 2) // 3),
        )

    def _regression_preservation_tasks(self, iteration: int) -> list[str]:
        assert self.parent_node
        claimed = set(self.claimed_tasks)
        parent_solved_tasks = self._node_solved_tasks(self.parent_node)
        target_solved = [t for t in parent_solved_tasks if t not in claimed]
        if not target_solved:
            return []
        # Small subsets: covering every parent-solved task is cheap and
        # gives the strongest possible preservation guarantee.
        if 0 < len(self.cfg.subset_tasks) <= 10:
            return target_solved
        stats = tree.task_outcome_stats(
            self.conn,
            campaign=self.cfg.campaign,
            subset=self.cfg.subset_label,
        )
        fragile = tree.fragile_tasks_from_stats(stats)
        required = list(dict.fromkeys(
            [t for t in self._node_improved_tasks(self.parent_node) if t not in claimed] +
            [t for t in target_solved if t in fragile]
        ))
        target_k = max(
            self._resolver_canary_target_count(len(target_solved)),
            len(required),
        )
        if len(required) >= target_k:
            return required[:target_k] if target_k > 0 else required
        sampled = generalization.pick_canary_tasks(
            passing_tasks=target_solved,
            claimed_tasks=self.claimed_tasks + required,
            k=target_k - len(required),
            rng_seed=f"{self.pipeline_id}:regression:{iteration}",
        )
        return list(dict.fromkeys(required + sampled))

    def _update_sticky_canary(
        self, iteration: int, rewards: dict[str, float],
    ) -> None:
        """Add any newly-broken parent-solved tasks to the sticky canary.

        Called after each iteration's mini-eval. A task qualifies for sticky
        promotion when ALL of:
          - this is a `regression_resolve` pipeline
          - the task is in `parent.solved_tasks` (i.e. parent succeeded on it)
          - the task is NOT in `claimed_tasks` (we're not trying to fix it
            in this pipeline; if reward < 1.0 here that's a regression vs
            parent, not "still failing same as before")
          - this iteration's mini-eval reward is < 1.0

        Capped at `STICKY_CANARY_MAX` with FIFO eviction by `iteration first
        observed broken` so a single noisy task can't blow up cost.
        """
        if self.cfg.pipeline_kind != "regression_resolve" or not self.parent_node:
            return
        parent_solved = set(self._node_solved_tasks(self.parent_node))
        claimed = set(self.claimed_tasks)
        for task, reward in rewards.items():
            if reward >= 1.0:
                continue
            if task not in parent_solved or task in claimed:
                continue
            if task in self._sticky_canary:
                continue
            self._sticky_canary[task] = iteration
        # Evict oldest until we're at or below the cap. `dict` preserves
        # insertion order in Python 3.7+, so iterating gives us FIFO.
        while len(self._sticky_canary) > STICKY_CANARY_MAX:
            oldest = next(iter(self._sticky_canary))
            del self._sticky_canary[oldest]

    # ─── Phase 4: pick best commit ────────────────────────────────────

    def _phase4_pick_best_commit(self) -> None:
        """Ask cursor-agent to review the kept iterations and pick the best
        commit to keep before running the final eval.

        Behaviour:
          - 0 kept iterations: skip (the loop never produced a candidate;
            `_finalize` will mark the node `no_change`).
          - 1 kept iteration:  short-circuit to that commit. No agent call.
          - 2+ kept iterations: render `prompts/select.md` with each
            iteration's tip + claimed-task rewards + canary results,
            run cursor-agent in plan mode (read-only — we do the
            `git reset --hard` ourselves), parse the
            `<<<SELECTED_COMMIT>>>` block, and reset the worktree.

        If the agent picks the **parent's** commit, that's a deliberate
        "abandon this branch" signal — we keep the worktree at parent and
        `_finalize` will mark `no_change`.

        Errors (agent crash, unparseable output, invalid SHA) fall back to
        the **most recent** kept iteration's tip — the same behaviour as
        before this phase existed, so a flaky picker never makes the
        pipeline worse than the no-picker baseline.
        """
        assert self.parent_node and self.child_node and self.worktree

        kept = [o for o in self.iterations if o.committed_shas and not o.reverted]
        if not kept:
            self.log.info("phase4: no kept iterations — skipping picker")
            return

        # The TIP of each kept iteration is its newest commit. `committed_shas`
        # is the output of `worktree.commits_since(pre_iter_sha)` which is
        # newest-first → `committed_shas[0]` is the iteration's tip after
        # all its commits were applied.
        candidates = [
            {
                "iteration": out.iteration,
                "short_sha": worktree.short_sha(out.committed_shas[0]),
                "full_sha": out.committed_shas[0],
                "commits": list(reversed(out.committed_shas)),
                "claimed_rewards": {
                    t: out.rewards_per_task.get(t, 0.0) for t in self.claimed_tasks
                },
                "canary_tasks": out.canary_tasks,
                "failed_canary_tasks": out.failed_canary_tasks,
                "canary_passed": out.canary_passed,
                "canary_failures": len(out.failed_canary_tasks),
                "canary_total": len(out.canary_tasks),
                "canary_failure_rate": (
                    len(out.failed_canary_tasks) / len(out.canary_tasks)
                    if out.canary_tasks else 0.0
                ),
                "claimed_wins": sum(
                    1 for t in self.claimed_tasks
                    if out.rewards_per_task.get(t, 0.0) >= 1.0
                ),
                "claimed_total": len(self.claimed_tasks),
                # Without this the picker is blind to the entire point of a
                # subtractive candidate: its capability numbers are EQUAL to the
                # parent's by design, so on capability alone it always reads as
                # "gained nothing" and gets abandoned.
                "complexity": self._candidate_complexity(out.committed_shas[0]),
                # Measured spend, not measured text. The only axis on which a real
                # harness change produced a resolvable effect (docs/RESULTS_0802.md
                # §2), and one a good consolidation moves while score and line
                # count stay flat. Empty string keeps select.md's block hidden.
                "efficiency": self._candidate_efficiency(out),
                "mini_eval_net_gain": self._mini_eval_net_gain(out),
                "mini_eval_job_dir": (
                    str(out.mini_eval_job_dir) if out.mini_eval_job_dir else None
                ),
                # Graded progress signal (DARWINX_GATE_PROGRESS_SIGNAL=1): the raw
                # k-sample pass-rate per claimed task (0..1) before majority-vote
                # binarization. Lets the picker keep a candidate that made real
                # progress (e.g. 0/3 -> 1/3) on a not-yet-flipped claimed task,
                # instead of abandoning every no-clean-win iteration. Empty dict
                # when the signal is off, so select.md's block stays hidden.
                "claimed_pass_rates": (
                    {t: round(out.pass_rates_per_task.get(t, 0.0), 3)
                     for t in self.claimed_tasks}
                    if _progress_signal_on() else {}
                ),
                "claimed_progress": (
                    round(sum(out.pass_rates_per_task.get(t, 0.0)
                              for t in self.claimed_tasks), 3)
                    if _progress_signal_on() else 0.0
                ),
            }
            for out in kept
        ]

        picked: str | None
        if len(candidates) == 1:
            picked = candidates[0]["full_sha"]
            self.log.info(
                "phase4: only one kept iteration; auto-picking %s",
                worktree.short_sha(picked),
            )
        else:
            picked = self._invoke_picker_agent(candidates)
            if picked is None:
                fallback = candidates[-1]["full_sha"]
                self.log.warning(
                    "phase4: agent didn't produce a valid pick; falling back "
                    "to the most recent kept iteration (%s)",
                    worktree.short_sha(fallback),
                )
                picked = fallback

        self._apply_picked_commit(picked)

    def _shared_panel_job_dir(self, node: "tree.Node | None") -> Path | None:
        """The node's shared-panel eval, not the thin per-iteration mini-eval.

        The efficiency signal needs ~60 shared tasks to resolve; a mini-eval is
        8-13, so read over it the vote is directional at best. For a compaction
        the shared ranking panel is the only set big enough to mean anything.
        """
        if node is None:
            return None
        try:
            ev = tree.node_search_eval(self.conn, campaign=self.cfg.campaign, node_id=node.id)
            path = getattr(ev, "job_log_path", None) if ev is not None else None
            if path and Path(path).exists():
                return Path(path)
        except Exception:
            pass
        job_path = self._node_eval_job_path(node)
        return Path(job_path) if job_path else None

    def _efficiency_vote_down(self) -> bool:
        """Did the candidate spend less reasoning per task than its parent?

        Reports the per-task VOTE rather than a ratio of means: re-running the
        same harness moved mean reasoning tokens by +10% while a real harness
        change moved it -21%, so the mean is inside its own noise. The share of
        tasks that moved down separated cleanly (66% vs 40%). A thin overlap is
        reported as no evidence rather than as a win.
        """
        try:
            from . import harness_efficiency as he
            child_dir = None
            if self.iterations:
                child_dir = getattr(self.iterations[-1], "mini_eval_job_dir", None)
            parent_dir = self._shared_panel_job_dir(self.parent_node)
            if not parent_dir or not child_dir:
                return False
            d = he.delta(parent_dir, child_dir)
            if not d or d.get("vote_thin"):
                return False
            return d.get("vote_frac", 0) > 0.5
        except Exception:
            return False

    def _candidate_efficiency(self, out: "IterationOutcome") -> str:
        """Spend of this iteration's mini-eval against the previous run's, or "".

        Compared only over tasks the candidate did not fail: a run that bails in
        two calls is cheap for the wrong reason. Off unless
        DARWINX_GATE_EFFICIENCY_SIGNAL is set, because it changes what the picker reads.
        """
        try:
            from . import harness_efficiency as he
            if not he.enabled() or not out.mini_eval_job_dir:
                return ""
            baseline = self._efficiency_baseline_job_dir(out)
            if not baseline:
                return ""
            solved = {t for t, r in out.rewards_per_task.items() if r >= 1.0}
            return he.summary_line(baseline, out.mini_eval_job_dir, solved or None)
        except Exception:
            return ""

    def _efficiency_baseline_job_dir(self, out: "IterationOutcome") -> Path | None:
        """The run to compare this iteration's spend against.

        The most recent kept iteration before this one, else the parent node's
        baseline eval -- the same ladder _iteration_input_logs walks, so the
        comparison tracks whatever the candidate was actually built on top of.
        """
        baseline: Path | None = None
        for prev in self.iterations:
            if prev is out:
                break
            if prev.mini_eval_job_dir and not prev.reverted:
                baseline = prev.mini_eval_job_dir
        if baseline is not None:
            return baseline
        if not self.parent_node:
            return None
        job_path = self._node_eval_job_path(self.parent_node)
        return Path(job_path) if job_path else None

    def _candidate_complexity(self, sha: str) -> str:
        """One-line harness size/branch delta of a candidate vs the parent."""
        try:
            from . import harness_complexity as hc
            d = hc.delta(
                str(self.worktree.monet_dir),
                getattr(self.parent_node, "commit_sha", None), sha,
            )
            if not d:
                return "unavailable"
            return (f"{d['d_total_loc']:+d} lines, {d['d_branches']:+d} branches "
                    f"(now {d['after']['total_loc']} lines)")
        except Exception:
            return "unavailable"

    def _picker_subtractive_block(self) -> str:
        """Tell the picker how to read a subtractive candidate, or nothing at all.

        select.md's standing rule is "pick the parent when no candidate's reward
        AND pass-rate beat it". For a prune or a consolidation those are EQUAL to
        the parent whenever it succeeded, so that rule abandons every successful
        one -- which is exactly what happened to a consolidation the judge had
        already PROMOTEd. Returns "" for ordinary nodes so their prompt is
        unchanged.
        """
        try:
            if not self._subtractive():
                return ""
            consolidate = self._is_consolidate_node()
        except Exception:
            # Prompt decoration must never be able to break commit selection.
            return ""
        kind = "CONSOLIDATE (rewrite for simplicity)" if consolidate else "PRUNE (subtraction)"
        return (
            f"\n## THIS IS A {kind} NODE — the selection rule below is INVERTED\n\n"
            "This node's goal was NOT to raise the score. It was to hold capability "
            "while making the harness smaller or structurally simpler. So:\n\n"
            "- **Equal claimed rewards and pass-rates vs the parent is SUCCESS here, "
            "not a no-op.** Each candidate's `complexity` line reports its harness "
            "size and branch-count change against the parent.\n"
            "- **Pick the candidate that preserves capability with the LARGEST real "
            "simplification** (most lines removed, or most branches removed — a "
            "branch reduction at similar line count is the stronger result, since "
            "folding several special cases into one general path is the intended "
            "move).\n"
            "- **Pick the parent ONLY if** every candidate either regressed a "
            "claimed task or a canary, or simplified nothing (complexity change "
            "of roughly zero, or positive). Do NOT pick the parent merely because "
            "no candidate improved the score — improving the score was not the "
            "job.\n"
        )

    def _invoke_picker_agent(self, candidates: list[dict[str, Any]]) -> str | None:
        """Render the select.md prompt, run cursor-agent (plan mode),
        and return the picked full SHA (or None on any failure path).
        """
        assert self.parent_node and self.worktree
        parent_full = self.parent_node.commit_sha or ""
        prompt = cursor_agent.render_prompt(
            self._template_path("select.md"),
            {
                "wt_dir": str(self.worktree.eval_dir),
                "candidates": candidates,
                "kept_iterations": len(candidates),
                "claimed_tasks": self.claimed_tasks,
                "parent_short_sha": worktree.short_sha(parent_full or "?"),
                "parent_full_sha": parent_full,
                "subset_label": self.cfg.subset_label,
                "subtractive_block": self._picker_subtractive_block(),
                "max_iters": self.cfg.max_loop_iters,
            },
        )
        self._save_prompt(0, "select", prompt)

        if self.cfg.proposer_sandbox:
            # The select stage runs in its own sandbox like analyze / implement (osworld-v2).
            result, breach = self._run_proposer(
                0, "select", prompt, plan_mode=True,
                timeout_s=self.cfg.picker_timeout_s, log_name="select.log",
            )
            if breach:
                self.log.error("select sandbox %s", breach)
                return None
        else:
            result = meta_agent.run(
                prompt,
                workspace=self.worktree.eval_dir,
                log_path=self.cursor_log_dir / "select.log",
                model=self.cfg.meta_model,
                plan_mode=True,                    # read-only; orchestrator does the reset
                timeout_s=self.cfg.picker_timeout_s,
                reasoning_effort=self.cfg.meta_effort,
            )
        if result.error:
            self.log.warning("phase4: cursor-agent failed: %s", result.error)
            return None

        raw_pick = _parse_picked_commit(result.text or "")
        if not raw_pick:
            self.log.warning(
                "phase4: agent reply lacked a <<<SELECTED_COMMIT>>> block",
            )
            return None

        resolved = _resolve_pick_against_candidates(
            raw_pick, candidates, parent_full,
        )
        if resolved is None:
            self.log.warning(
                "phase4: agent's pick %r is not one of the valid candidates "
                "(parent or kept iteration tip)", raw_pick,
            )
            return None
        self.log.info(
            "phase4: agent picked %s%s",
            worktree.short_sha(resolved),
            " (parent — abandon branch)" if resolved == parent_full else "",
        )
        return resolved

    def _apply_picked_commit(self, picked_sha: str) -> None:
        """Reset the worktree to `picked_sha` and reconcile node columns.

        Trims `commits_json` to the prefix up-to-and-including the pick
        (so the DB stops claiming commits that no longer exist on the
        branch), updates `commit_sha`, and records `picked_commit_sha`.
        """
        assert self.worktree and self.child_node and self.parent_node
        worktree.reset_to(self.worktree.monet_dir, picked_sha)

        # Defense-in-depth: re-read from the DB before computing the
        # trimmed commits list. `_run_iteration` already refreshes
        # `self.child_node` after each `tree.append_commits`, but the
        # cost is one cheap SELECT and the alternative — silently
        # writing `commits_json=[]` back to a node that DID stick
        # iterations — is the exact regression that left pipeline
        # 271cc003 with `score=None` and no PR after both targets
        # passed. Always read the canonical state right before we
        # overwrite it.
        self.child_node = tree.get_node(self.conn, self.child_node.id)
        current = self.child_node.commits
        if picked_sha == self.parent_node.commit_sha:
            new_commits = []
        elif picked_sha in current:
            new_commits = current[: current.index(picked_sha) + 1]
        else:
            # Picked SHA isn't in our recorded list — shouldn't happen
            # because phase 4 validated against candidates whose SHAs
            # came from `IterationOutcome.committed_shas`, which are
            # the same SHAs `tree.append_commits` persisted. But if it
            # somehow does, preserve the chain (the worktree is now at
            # `picked_sha` so leaving `commits` intact at least keeps
            # `_finalize` from short-circuiting to no_change), and log
            # loudly so the regression is debuggable.
            self.log.warning(
                "phase4: picked %s not in tracked commits %s — keeping "
                "the existing commits_json so _finalize still runs the "
                "final eval; this should never happen",
                worktree.short_sha(picked_sha),
                [worktree.short_sha(c) for c in current],
            )
            new_commits = current

        tree.update_node(
            self.conn, self.child_node.id,
            commit_sha=picked_sha,
            commits_json=new_commits,
            picked_commit_sha=picked_sha,
        )
        self.child_node = tree.get_node(self.conn, self.child_node.id)

    # ─── Phase 3 helpers ─────────────────────────────────────────────

    def _iteration_input_logs(self, i: int) -> Path:
        """Where the analyze prompt should look for failing-trial logs."""
        if i == 1:
            assert self.parent_node
            job_path = self._node_eval_job_path(self.parent_node)
            assert job_path
            return Path(job_path)
        # Use last iteration's mini-eval dir.
        for prev in reversed(self.iterations):
            if prev.mini_eval_job_dir:
                return prev.mini_eval_job_dir
        # Fallback to baseline.
        assert self.parent_node
        job_path = self._node_eval_job_path(self.parent_node)
        assert job_path
        return Path(job_path)

    def _read_test_outputs(self, job_dir: Path) -> list[str]:
        """For each claimed task, return the contents of its trial's
        verifier/test-stdout.txt (used as a denylist by the static scanner)."""
        outputs: list[str] = []
        for task in self.claimed_tasks:
            for trial_dir in job_dir.glob(f"{task}__*"):
                f = trial_dir / "verifier" / "test-stdout.txt"
                try:
                    outputs.append(f.read_text())
                except OSError:
                    pass
        return outputs

    def _trials_for(
        self,
        task: str,
        job_dir: Path,
        result: eval_runner.EvalResult | None = None,
    ) -> list[dict[str, Any]]:
        trial_names = {
            trial_dir.name for trial_dir in job_dir.glob(f"{task}__*")
            if trial_dir.is_dir()
        }
        if result is not None:
            trial_names.update(
                trial_name
                for trial_name in result.rewards_per_task
                if eval_runner.task_base(trial_name) == task
            )
        out = []
        for trial_name in sorted(trial_names):
            trial_dir = job_dir / trial_name
            reward = None
            if result is not None and trial_name in result.rewards_per_task:
                reward = float(result.rewards_per_task[trial_name])
            else:
                try:
                    rt = (trial_dir / "verifier" / "reward.txt").read_text().strip()
                    reward = float(rt)
                except (OSError, ValueError):
                    reward = 0.0
            out.append({
                "task": task,
                "name": trial_name,
                "dir": str(trial_dir),
                "reward": reward,
                "transcript": str(trial_dir / "agent" / "transcript.md"),
                "trajectory": str(trial_dir / "agent" / "trajectory.json"),
                "verifier_stdout": str(trial_dir / "verifier" / "test-stdout.txt"),
                "reward_file": str(trial_dir / "verifier" / "reward.txt"),
                "trial_log": str(trial_dir / "trial.log"),
            })
        return out

    def _task_trial_groups_for(self, tasks: list[str], job_dir: Path) -> list[dict[str, Any]]:
        try:
            result = eval_runner.parse_existing_result_dir(job_dir)
        except (OSError, ValueError, json.JSONDecodeError):
            result = None
        groups: list[dict[str, Any]] = []
        for task in tasks:
            trials = self._trials_for(task, job_dir, result)
            if result is not None:
                status = result.task_outcomes.get(task, "unknown")
            else:
                rewards = [float(t["reward"]) for t in trials]
                has_pass = any(r >= 1.0 for r in rewards)
                has_fail = any(r < 1.0 for r in rewards)
                if has_pass and has_fail:
                    status = "partially_solved"
                elif has_pass:
                    status = "solved"
                elif has_fail:
                    status = "unsolved"
                else:
                    status = "unknown"
            groups.append({
                "task": task,
                "status": status,
                "trial_count": len(trials),
                "passed_count": sum(1 for t in trials if float(t["reward"]) >= 1.0),
                "failed_count": sum(1 for t in trials if float(t["reward"]) < 1.0),
                "job_dir": str(job_dir),
                "trials": trials,
            })
        return groups

    def _lineage_depth(self) -> int:
        """How many accepted nodes separate the parent from the campaign root."""
        depth = 0
        node = self.parent_node
        seen: set[str] = set()
        while node is not None and node.parent_id and node.id not in seen:
            seen.add(node.id)
            depth += 1
            node = tree.get_node(self.conn, node.parent_id)
        return depth

    def _variant_kinds(self) -> dict[str, str]:
        """node_id -> consolidate|prune, from this campaign's marker file.

        The kind a node was drawn as is not in the schema, and it has to survive
        across processes: the worker that decides "this lineage has had two
        additive accepts" is not the worker that produced them.
        """
        out: dict[str, str] = {}
        try:
            path = self.campaign_dir / "variant_kinds.jsonl"
            if not path.is_file():
                return out
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                nid, kind = rec.get("node_id"), rec.get("kind")
                if nid and kind:
                    out[str(nid)] = str(kind)
        except Exception:
            return out
        return out

    def _record_variant_kind(self, kind: str) -> None:
        try:
            nid = getattr(self.child_node, "id", None) or getattr(self, "pipeline_id", None)
            if not nid:
                return
            with open(self.campaign_dir / "variant_kinds.jsonl", "a") as fh:
                fh.write(json.dumps(
                    {"node_id": nid, "pipeline_id": self.pipeline_id, "kind": kind}) + "\n")
        except Exception:
            return

    def _additive_accepts_since_compact(self) -> int:
        """Accepted additive ancestors of the parent since the last compaction."""
        parent = getattr(self, "parent_node", None)
        conn = getattr(self, "conn", None)
        if parent is None or conn is None:
            return 0
        kinds = self._variant_kinds()
        count = 0
        seen: set[str] = set()
        node = parent
        while node is not None and node.parent_id and node.id not in seen:
            seen.add(node.id)
            if kinds.get(node.id, "additive") in {"consolidate", "prune"}:
                break
            if node.status in {"completed", "archived"}:
                count += 1
            node = tree.get_node(conn, node.parent_id)
        return count

    def _complexity_up_fitness_flat(self) -> bool:
        """Harness grew since the root while the parent's score did not move."""
        if not _consolidate_on_bloat():
            return False
        parent = getattr(self, "parent_node", None)
        wt = getattr(self, "worktree", None)
        monet = getattr(wt, "monet_dir", None) if wt is not None else None
        conn = getattr(self, "conn", None)
        if parent is None or not monet or not parent.commit_sha or parent.score is None:
            return False
        root = parent
        seen: set[str] = set()
        while conn is not None and root.parent_id and root.id not in seen:
            seen.add(root.id)
            nxt = tree.get_node(conn, root.parent_id)
            if nxt is None:
                break
            root = nxt
        if not root.commit_sha or root.commit_sha == parent.commit_sha:
            return False
        try:
            from . import harness_complexity as hc
            d = hc.delta(str(monet), root.commit_sha, parent.commit_sha)
        except Exception:
            return False
        if not d or d.get("d_total_loc", 0) <= 0:
            return False
        return float(parent.score) <= 0.05

    def _must_consolidate(self) -> bool:
        """Scheduled compaction: K additive accepts, or growth without fitness."""
        if not _consolidate_enabled():
            return False
        try:
            k = _consolidate_force_k()
            if k and self._additive_accepts_since_compact() >= k:
                return True
            return self._complexity_up_fitness_flat()
        except Exception:
            return False

    def _is_consolidate_node(self) -> bool:
        """Whether this pipeline is a CONSOLIDATE (rewrite-for-simplicity) node.

        The scheduled trigger is checked first (see ``_consolidate_force_k``).
        The depth lottery remains as a fallback so a config that only sets a
        rate behaves as before. PRUNE still wins a coincident draw -- their
        prompts and accept rules contradict each other -- except when compaction
        is *scheduled*, which outranks a prune draw rather than being skipped by
        it.
        """
        if getattr(self, "_consolidate_node", None) is not None:
            return self._consolidate_node
        if getattr(self, "cfg", None) is not None and self._is_lane_node():   # lanes: never
            self._consolidate_node = False
            return False
        decided = False
        try:
            if _consolidate_enabled():
                if self._must_consolidate():
                    decided = True
                elif not self._is_prune_node():
                    depth = self._lineage_depth()
                    if depth >= _consolidate_min_lineage():
                        import hashlib
                        digest = hashlib.sha1(f"consolidate:{self.pipeline_id}".encode()).digest()
                        draw = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
                        decided = draw < _consolidate_rate(depth)
        except Exception as exc:  # noqa: BLE001 — never block the loop
            self.log.debug("consolidate lottery skipped (%s); treating as evolve node", exc)
            decided = False
        self._consolidate_node = decided
        if decided:
            self._record_variant_kind("consolidate")
            self.log.info(
                "CONSOLIDATE node: this pipeline attempts a REWRITE for simplicity "
                "(may restructure prior edits AND pre-evolve code; judged on "
                "capability held + complexity reduced)"
            )
        return decided

    def _simplification_win(self, removed: int, added: int) -> bool:
        """Did this behaviour-preserving candidate actually simplify the harness?

        A PRUNE is judged on raw line count: deleting is its whole job.

        A CONSOLIDATE cannot be, because the rewrite it exists to make is often
        line-neutral -- three special-case branches folded into one general
        mechanism can add as many lines as it removes while being unambiguously
        simpler. So it is judged on measured complexity, and a drop in BRANCHES
        counts even when the line count does not move. If complexity cannot be
        measured we fall back to the line-count rule rather than accept on faith.
        """
        if not self._is_consolidate_node():
            return removed > added
        try:
            from . import harness_complexity as hc
            d = hc.delta(
                str(self.worktree.monet_dir),
                getattr(self.parent_node, "commit_sha", None),
                worktree.head_sha(self.worktree.monet_dir),
            )
        except Exception:
            d = {}
        if not d:
            return removed > added
        if d["d_total_loc"] < 0 or d["d_branches"] < 0:
            return True
        # Last resort for a genuinely line- and branch-neutral rewrite: did the
        # model need less reasoning per task under it? Complexity is a property
        # of the text, this is a property of the behaviour.
        return self._efficiency_vote_down()

    def _subtractive(self) -> bool:
        """Prune or consolidate: the variants exempt from the additive contracts."""
        return self._is_prune_node() or self._is_consolidate_node()

    def _complexity_evidence(self) -> str:
        """Harness size/branching before vs after, for the verdict. Never raises."""
        try:
            from . import harness_complexity as hc
            parent_sha = getattr(self.parent_node, "commit_sha", None)
            child_sha = worktree.head_sha(self.worktree.monet_dir)
            return hc.render_for_prompt(
                hc.delta(str(self.worktree.monet_dir), parent_sha, child_sha)
            )
        except Exception:
            return ""

    def _is_prune_node(self) -> bool:
        """Whether this pipeline is a PRUNE (subtraction) node.

        Drawn locally from a hash of the pipeline id rather than scheduled by the
        supervisor. Each worker draws independently, the campaign-wide fraction
        converges on ``DARWINX_GATE_PRUNE_RATE``, and the CLI / worker-spawn surface is
        untouched -- a prune node is an ordinary evolve worker that reads a
        different prompt and is judged by a different rule.

        Suppressed near the root, where a clean base-rooted campaign has nothing
        accumulated to remove.
        """
        if self._prune_node is not None:
            return self._prune_node
        if getattr(self, "cfg", None) is not None and self._is_lane_node():   # lanes: never
            self._prune_node = False
            return False
        decided = False
        try:
            # A *scheduled* compaction outranks a prune draw. Without this the
            # prune lottery could consume the very node the trigger reserved for
            # folding the last K additive commits together.
            if self._must_consolidate():
                decided = False
            elif _prune_enabled() and _prune_rate() > 0.0:
                depth = self._lineage_depth()
                if depth >= _prune_min_lineage():
                    import hashlib
                    digest = hashlib.sha1(f"prune:{self.pipeline_id}".encode()).digest()
                    draw = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
                    decided = draw < _prune_rate()
                else:
                    self.log.debug(
                        "prune lottery skipped: lineage depth %d < %d",
                        depth, _prune_min_lineage(),
                    )
        except Exception as exc:  # noqa: BLE001 — never block the loop
            self.log.debug("prune lottery skipped (%s); treating as evolve node", exc)
            decided = False
        self._prune_node = decided
        if decided:
            self._record_variant_kind("prune")
            self.log.info(
                "PRUNE node: this pipeline attempts SUBTRACTION of accumulated "
                "modifications (rate=%.2f, lineage depth>=%d)",
                _prune_rate(), _prune_min_lineage(),
            )
        return decided

    def _prune_dossier_block(self) -> str:
        """Inventory of what this lineage ACCUMULATED, for the prune proposer.

        A prune proposer cannot act without this: it has to know which parts of
        the agent are this campaign's evolution artifacts (fair game) and which
        are stock product behavior (off limits). Built by diffing the parent
        against the campaign ROOT -- everything in that diff was added by
        evolution, by definition.

        Returns "" for non-prune nodes so the additive prompt is unchanged, and on
        any failure, so a dossier problem degrades the prune into a no-target node
        rather than breaking the run.
        """
        # A CONSOLIDATE node needs this even more than a PRUNE: the dossier is the
        # list of accumulated modifications that are candidates for being folded
        # together, and without it the rewrite has to rediscover the lineage.
        if not self._subtractive():
            return ""
        try:
            import subprocess

            monet_dir = self._worktree_monet_dir()
            if not (monet_dir and self.parent_node and self.parent_node.commit_sha):
                return ""
            root = self.parent_node
            seen: set[str] = set()
            while root is not None and root.parent_id and root.id not in seen:
                seen.add(root.id)
                nxt = tree.get_node(self.conn, root.parent_id)
                if nxt is None:
                    break
                root = nxt
            root_sha = root.commit_sha if root else None
            if self.cfg.lineage_root_commit:
                # R55: the configured lineage root, like the lineage history, so a sub-run rooted
                # at a kept node K still sees everything evolution added since the root.
                root_sha = self._lineage_root_commit() or None
            if not root_sha or root_sha == self.parent_node.commit_sha:
                return ""

            def _git(*args: str) -> str:
                res = subprocess.run(
                    ["git", "-C", str(monet_dir), *args],
                    capture_output=True, text=True, timeout=30,
                )
                return res.stdout if res.returncode == 0 else ""

            span = f"{root_sha}..{self.parent_node.commit_sha}"
            commits = _git("log", "--oneline", "--no-decorate", span).strip()
            stat = _git("diff", "--stat", span).strip()
            # Skills the lineage added. Asking git for one hardcoded registry file found nothing
            # on an evolvee that keeps skills as directories, which left the prune dossier claiming
            # the lineage had accumulated no skills at all. Filter the lineage's changed files by
            # this evolvee's own skill predicate instead, then name the skills two ways: registry
            # entries for a JS array, and directory names for a skills/ tree.
            lineage_files = [f for f in _git("diff", "--name-only", span).splitlines() if f]
            skill_files = [f for f in lineage_files if generalization.is_skill_path(f)]
            # Plugins the lineage loaded in are prune targets on the same footing as skills: a dead
            # hook still runs on every task. A dossier that lists only skills leaves a PRUNE node
            # unable to propose removing one, so it would report the lineage as having added none.
            plugin_files = [f for f in lineage_files if generalization.is_plugin_path(f)]
            skill_diff = _git("diff", "-U0", span, "--", *skill_files) if skill_files else ""
            added_skills = [
                ln.split("name:", 1)[1].strip().strip("'\",: ")
                for ln in skill_diff.splitlines()
                if ln.startswith("+") and "name:" in ln
            ]
            for f in skill_files:                       # directory-style skills: skills/<name>/...
                parts = [seg for seg in f.split("/") if seg]
                for idx, seg in enumerate(parts[:-1]):
                    if seg.lower() == "skills" and parts[idx + 1] not in added_skills:
                        added_skills.append(parts[idx + 1])
            solved = self._node_solved_tasks(self.parent_node) or []

            out = ["\n## PRUNE DOSSIER — what this lineage ACCUMULATED on top of the base\n"]
            out.append(
                f"Campaign root: `{worktree.short_sha(root_sha)}` (the clean base agent).\n"
                f"Parent under review: `{worktree.short_sha(self.parent_node.commit_sha)}`.\n"
                "Everything below was ADDED by evolution and is therefore a legitimate "
                "prune target. Anything NOT below is stock product behavior — leave it alone.\n"
            )
            if commits:
                out.append("### Lineage commits (newest first)\n```text\n" + commits[:4000] + "\n```\n")
            if stat:
                out.append("### Cumulative diff vs base\n```text\n" + stat[-2500:] + "\n```\n")
            if added_skills:
                out.append(
                    "### Skill-registry entries this lineage added\n"
                    + "\n".join(f"- `{s}`" for s in dict.fromkeys(added_skills))
                    + "\n\nA cue-gated skill that never fires still costs prompt budget on "
                    "EVERY task. These are the highest-yield candidates to check for "
                    "deadness or redundancy.\n"
                )
            if plugin_files:
                out.append(
                    "### Plugins this lineage added\n"
                    + "\n".join(f"- `{f}`" for f in dict.fromkeys(plugin_files))
                    + "\n\nEach is loaded on EVERY task through its hook, so a plugin whose hook "
                    "never changes an outcome is pure overhead — check these for deadness too.\n"
                )
            if solved:
                out.append(
                    "### Currently SOLVED tasks — removal must not regress these\n```text\n"
                    + ", ".join(solved[:60]) + "\n```\n"
                )
            return "".join(out)
        except Exception as exc:  # noqa: BLE001 — advisory context, never fatal
            self.log.warning("prune dossier failed (ignored): %s", exc)
            return ""

    # ── Lineage: SEEN/HELDOUT bookkeeping (R25, R27, R46), lineage history (R44, R49, R59, R68),
    # near-miss repair (R52, R71) and the configured lineage root (R50, R55) ──────────────────
    # Every method below is reached only when its PipelineConfig field is set:
    # lineage_history, lineage_heldout_tasks / lineage_heldout_append, near_miss_repair,
    # lineage_root_commit. With all of them unset, _run_iteration, _finalize and the prompt
    # builders run MAIN's code and nothing here is called.

    def _lineage_files_on(self) -> bool:
        """SEEN.json / HELDOUT.json bookkeeping: on with the lineage history or a held-out set
        to freeze or append to. Writes and commits files in the evolvee, so never by default."""
        return bool(self.cfg.lineage_history or self.cfg.lineage_heldout_tasks
                    or self.cfg.lineage_heldout_append)

    def _heldout_check_on(self) -> bool:
        """R27/R46 held-out preflight (reads HELDOUT.json at HEAD before the analyze stage)."""
        return bool(self.cfg.lineage_heldout_tasks or self.cfg.lineage_heldout_append)

    def _base_task(self, task) -> str:
        """The task a sample or variant id belongs to (``hooks.base_task_id``; identity by default)."""
        try:
            return str(self.hooks.base_task_id(str(task)))
        except Exception:  # noqa: BLE001 — a hook must never break the bookkeeping
            return str(task)

    def _skill_root(self) -> str:
        """The evolvee directory that holds its skills and the lineage files: the first configured
        skill-path marker that names a relative directory (``skill_path_markers``, e.g.
        ``memory/``), else "" (the checkout root)."""
        from .lineage_files import skill_root
        return skill_root()

    def _skill_pathspec(self) -> str:
        """git pathspec of the evolvee's skill files (the lineage-history and repair diffs)."""
        root = self._skill_root()
        return f"{root}/*/SKILL.md" if root else "*SKILL.md"

    def _lineage_files(self):
        from .lineage_files import LineageFiles
        return LineageFiles(self._skill_root(), base_task=self._base_task)

    def _results_root(self) -> Path:
        """The root the lineage readers scan (``lineage_history.state_dbs``, ``*heldout*`` runs)
        and under which ``lineage_<root12>/TASKS.json`` is written: ``lineage_results_root`` when
        set (the shared results root holding every campaign's run dir), else this run's own
        ``reports_root`` (nothing outside it is read or written)."""
        if self.cfg.lineage_results_root:
            return Path(self.cfg.lineage_results_root)
        return Path(self.cfg.reports_root)

    def _lineage_repos(self) -> list[str]:
        """The evolvee worktree and its origin (rejected nodes' commits may live only there)."""
        monet = str(self.worktree.monet_dir)
        origin = subprocess.run(["git", "-C", monet, "remote", "get-url", "origin"],
                                capture_output=True, text=True, check=False).stdout.strip()
        return [monet, origin]

    def _lineage_root_commit(self) -> str:
        """The lineage root commit: ``lineage_root_commit`` when set (R50: a campaign rooted at a
        kept node K of an older lineage still belongs to that lineage), else the commit at the
        root of this campaign's tree."""
        configured = str(self.cfg.lineage_root_commit or "").strip()
        if configured:
            return configured
        root = self.parent_node
        seen: set[str] = set()
        while root is not None and getattr(root, "parent_id", None) and root.id not in seen:
            seen.add(root.id)
            parent = tree.get_node(self.conn, root.parent_id)
            if parent is None:
                break
            root = parent
        return str(getattr(root, "commit_sha", "") or "")

    def _note_seen_prompt(self) -> None:
        """Queue a SEEN entry for every included trace, teacher and self-contrast trace of this
        analyze prompt, every repair trace and every lineage-history gate row. Kept for the whole
        pipeline: a rejected iteration's prompt was still seen by the lineage that continues."""
        lf = self._lineage_files()
        pending = self.__dict__.get("_seen_pending")
        if pending is None:
            pending = []
            self._seen_pending = pending
        node = getattr(getattr(self, "child_node", None), "id", None)
        pipeline_id = getattr(self, "pipeline_id", None)
        pending.extend(lf.prompt_entries(
            list(self.__dict__.get("_failing_pieces") or []),
            list(self.__dict__.get("_skill_teacher_files") or []),
            node=node, pipeline=pipeline_id,
            self_contrast=list(self.__dict__.get("_self_contrast_pieces") or []),
        ))
        for piece in self.__dict__.get("_repair_pieces") or []:          # R52
            row = lf.entry("repair_trace", node=node, pipeline=pipeline_id, trace_path=piece.get("traj"))
            pending.append((self._base_task(piece["task"]), row))
        # R44: gate rows of the lineage history name tasks the lineage already worked on.
        # Held-out tables are numbers only and get no entry (an entry would make the held-out
        # set "seen" and refuse its evaluation).
        pending.extend(lf.prior_attempt_entries(
            list(self.__dict__.get("_lineage_history_attempts") or []), node=node, pipeline=pipeline_id))

    def _note_sandbox_exposure(self, sandbox: Path) -> None:
        """Queue a SEEN entry for every task whose trace or instruction a stage sandbox holds."""
        rows = self._lineage_files().sandbox_entries(
            sandbox, claimed=list(self.claimed_tasks or []),
            node=getattr(getattr(self, "child_node", None), "id", None),
            pipeline=getattr(self, "pipeline_id", None),
        )
        for name in ("_seen_pending", "_sandbox_exposure"):
            bucket = self.__dict__.get(name)
            if bucket is None:
                bucket = []
                setattr(self, name, bucket)
            bucket.extend(rows)

    # ─── Proposer sandbox (``proposer_sandbox``; off by default). With it off, analyze, implement,
    # review, select and learnings call ``meta_agent.run`` in the eval worktree exactly as before
    # and nothing below runs. With it on, each of them runs through ``_run_proposer`` in a per-stage sandbox
    # (``sandbox.py`` / ``sandbox_enter.py``), the reads audit can reject the iteration, and the
    # review path commits the staged scope (the sandbox has no ``.git``).

    def _run_proposer(self, i: int, stage: str, prompt: str, *, plan_mode: bool, timeout_s: int, log_name: str):
        """``_run_proposer_in_sandbox`` with the lineage files (SEEN.json, HELDOUT.json) out of
        the worktree for the whole stage (the skill directory is a live bind into the sandbox),
        so the proposer can neither read nor edit them (R27). A file present after the stage was
        written by the proposer: recorded for the lint, then replaced by the saved bytes."""
        hidden = self._hide_lineage_files()
        try:
            return self._run_proposer_in_sandbox(i, stage, prompt, plan_mode=plan_mode,
                                                 timeout_s=timeout_s, log_name=log_name)
        finally:
            self._restore_lineage_files(hidden)

    def _hide_lineage_files(self) -> dict[str, bytes | None]:
        saved: dict[str, bytes | None] = {}
        if self.__dict__.get("worktree") is None:
            return saved
        monet = Path(self.worktree.monet_dir)
        for rel in self._lineage_files().files:
            path = monet / rel
            saved[rel] = path.read_bytes() if path.is_file() else None
            if path.exists():
                path.unlink()
        return saved

    def _restore_lineage_files(self, saved: dict[str, bytes | None]) -> None:
        if self.__dict__.get("worktree") is None:
            return
        monet = Path(self.worktree.monet_dir)
        tampered = self.__dict__.get("_lineage_tamper")
        if tampered is None:
            tampered = set()
            self._lineage_tamper = tampered
        for rel, body in saved.items():
            path = monet / rel
            if path.exists():
                tampered.add(rel)
                self.log.error("proposer wrote %s during a stage; restoring the pipeline's copy", rel)
                path.unlink()
            if body is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)

    def _sandbox_rules_block(self) -> str:
        """The sandbox rules for the analyze / implement prompts (``sandbox.sandbox_rules_block``);
        "" with ``proposer_sandbox`` off, so the default prompts are unchanged. Edit roots: the
        skill root, plus ``hooks.lane_scope(lane)["allow"]`` for a code or env node. Owned files:
        the lineage files the stage hides (SEEN / HELDOUT) and the PROVENANCE sidecars."""
        if not self.cfg.proposer_sandbox:
            return ""
        from . import sandbox as sb
        from .lineage_files import HELDOUT_NAME, PROVENANCE_NAME, SEEN_NAME
        roots = [self._skill_root()]
        lane = "env" if self._is_env_node() else "code" if self._is_code_node() else None
        if lane is not None:
            roots += [p for p in (self._lane_scope(lane).get("allow") or []) if p not in roots]
        return sb.sandbox_rules_block(roots, [SEEN_NAME, HELDOUT_NAME, PROVENANCE_NAME])

    def _sandbox_policy(self):
        """The host-specific sandbox settings: ``sandbox_hide_paths`` / ``sandbox_strip_globs``."""
        from .sandbox import Policy
        return Policy.from_config(self.cfg.sandbox_hide_paths, self.cfg.sandbox_strip_globs)

    def _sandbox_layout(self) -> tuple[str, list[str]]:
        """(bind, mirror): the evolvee's skill directory (bound into the stage, so edits land in
        the worktree) and the lane trees (the first component of each ``allow`` prefix of
        ``hooks.lane_scope("code")`` / ``("env")``; copied in read-for-context, host paths
        stripped, never copied back — which is why pipeline start refuses proposer_sandbox with
        a code or env lane)."""
        bind = self._skill_root()
        mirror: list[str] = []
        for lane in ("code", "env"):
            for prefix in self._lane_scope(lane).get("allow") or []:
                top = prefix.strip("/").split("/", 1)[0]
                if top and top != bind and top not in mirror:
                    mirror.append(top)
        return bind, mirror

    def _sandbox_instructions(self, tasks: list[str]) -> dict[str, str] | None:
        """task -> instruction text for the stage's ``context/instructions/``: what
        ``_stop_for_missing_instruction`` read, else ``hooks.claimed_instructions``. {} with the
        default hooks (no instruction source); None when a task's text is blank or the hook
        fails."""
        if not self._hook_on("claimed_instructions"):
            return {}
        known = dict(self.__dict__.get("_instructions") or {})
        wanted = list(dict.fromkeys(str(t) for t in tasks))
        lookup = [t for t in wanted if not str(known.get(t) or "").strip()]
        try:
            fetched = dict(self.hooks.claimed_instructions(lookup) or {}) if lookup else {}
        except Exception as exc:  # noqa: BLE001 — no text is a missing instruction
            self.log.error("claimed_instructions failed: %s: %s", type(exc).__name__, exc)
            return None
        out = {t: str(known.get(t) or fetched.get(t) or "") for t in wanted}
        if any(not text.strip() for text in out.values()):
            return None
        return out

    def _run_proposer_in_sandbox(self, i: int, stage: str, prompt: str, *, plan_mode: bool, timeout_s: int, log_name: str):
        """Run one proposer stage inside the sandbox. Returns (result, breach).

        breach is None, ``deny``, ``unavailable``, ``ineffective``, ``unaudited`` or
        ``missing_instruction``. A deny is a sandbox_breach and must stop the iteration before
        mini-eval.
        """
        from . import sandbox as sb
        log_path = self.cursor_log_dir / log_name
        monet = Path(self.worktree.monet_dir)
        root = sb.SANDBOX_ROOT / self.pipeline_id / f"iter_{i}" / stage
        failing = []
        for task in list(self.claimed_tasks or []):
            for _task_id, sample, reward, path in self._failing_samples(task):
                if reward <= 0.99:
                    failing.append((sample, Path(path)))
        teachers = list(self.__dict__.get("_skill_teacher_files") or [])
        # R47: canaries are evaluated, never shown: no instruction file for a canary that is not
        # claimed (so no context/instructions/ entry and no SEEN entry for it).
        instructions = self._sandbox_instructions(
            [str(t) for t in (self.claimed_tasks or [])] + [str(t) for t, _p in teachers])
        if instructions is None:
            return None, "missing_instruction"
        policy = self._sandbox_policy()
        bind, mirror = self._sandbox_layout()
        check_path = self.pipeline_log_dir / f"iter_{i}_sandbox_check.txt"
        backend = str(meta_agent.active_backend() or "").replace("_", "-")
        try:
            if not bind:
                raise RuntimeError("no skill directory to bind (skill_path_markers names none)")
            sandbox, rewritten = sb.prepare_sandbox(
                root, monet,
                failing=failing,
                teachers=teachers,
                instructions=instructions,
                prompt=prompt,
                path_rewrites=[
                    (str(self.campaign_dir), "context"),
                    (str(self.worktree.eval_dir), "."),
                ],
                bind=bind, mirror=mirror, policy=policy,
            )
            self._note_sandbox_exposure(sandbox)
            spec = sb.write_spec(sandbox, monet, policy=policy, stage=stage, backend=backend, bind=bind)
            prefix = sb.command_prefix(spec)
            with check_path.open("a", encoding="utf-8") as handle:
                handle.write("wrapper: " + " ".join(prefix) + "\n")
        except Exception as exc:  # noqa: BLE001
            self.log.error("sandbox unavailable: %s", exc)
            return None, "unavailable"
        result = meta_agent.run(
            rewritten,
            workspace=sandbox,
            log_path=log_path,
            model=self.cfg.meta_model,
            plan_mode=plan_mode,
            timeout_s=timeout_s,
            reasoning_effort=self.cfg.meta_effort,
            command_prefix=prefix,
            sandbox=True,
        )
        try:
            inside = sandbox / "namespace_check.txt"
            if inside.is_file():
                with check_path.open("a", encoding="utf-8") as handle:
                    handle.write(inside.read_text(encoding="utf-8"))
            if result.exit_code == sb.SANDBOX_SETUP_EXIT:
                self.log.error("sandbox setup failed for %s", stage)
                return result, "unavailable"
            if result.exit_code == sb.SANDBOX_INEFFECTIVE_EXIT:
                self.log.error("sandbox not effective for %s", stage)
                return result, "ineffective"
            proof = check_path.read_text(encoding="utf-8") if check_path.is_file() else ""
            if not sb.sandbox_stage_effective(proof, stage):
                self.log.error("sandbox check missing or not empty for %s", stage)
                return result, "ineffective"
            opened, audit = load_stage_reads(log_path, claude_code=backend == "claude-code")
            if audit:
                self.log.error("reads audit unreadable for %s", stage)
                return result, audit
            report, denies = sb.reads_report(stage, opened, policy)
            existing = self.pipeline_log_dir / f"iter_{i}_reads.txt"
            previous = existing.read_text() if existing.is_file() else ""
            self._write_stage(f"iter_{i}_reads.txt", previous + report)
            if denies:
                self.log.error("sandbox breach in %s: %s", stage, denies[:3])
                return result, "deny"
            return result, None
        finally:
            stage_home = sandbox / "home"
            if stage_home.exists():
                shutil.rmtree(stage_home, ignore_errors=True)

    def _stop_for_missing_instruction(self, i: int, outcome) -> bool:
        """Read the claimed and canary tasks' instructions (``hooks.claimed_instructions``)
        before analyze. An empty instruction aborts before the stage. The text is not taken
        from a trajectory. With the default hooks there is no instruction source: no check."""
        if not self._hook_on("claimed_instructions"):
            return False
        canaries = [str(task) for task in (self.cfg.guard_canary_tasks or [])]
        needed = list(dict.fromkeys([str(task) for task in (self.claimed_tasks or [])] + canaries))
        try:
            got = dict(self.hooks.claimed_instructions(needed) or {})
        except Exception as exc:  # noqa: BLE001 — no text is a missing instruction
            self.log.error("claimed_instructions failed: %s: %s", type(exc).__name__, exc)
            got = {}
        texts = {task: str(got.get(task) or "") for task in needed}
        self._instructions = texts
        missing = [task for task, text in texts.items() if not text.strip()]
        if not missing:
            return False
        self.log.error("missing instruction: %s", " ".join(missing))
        outcome.reason = "missing_instruction"
        self._write_decision(i, "reject missing_instruction")
        self._persist_iteration_outcome(
            outcome, stage="analyze", outcome_name="missing_instruction",
        )
        return True

    def _rollback_proposer_tree(self) -> None:
        """Return the worktree to the pre-iteration commit and drop stray edits.

        ``reset_to`` drops tracked changes. Untracked files under the skill directory and the
        lane trees are removed so the next iteration starts clean.
        """
        sha = self.__dict__.get("_pre_iter_sha")
        if not sha or self.__dict__.get("worktree") is None:
            return
        monet = Path(self.worktree.monet_dir)
        worktree.reset_to(monet, sha)
        bind, mirror = self._sandbox_layout()
        roots = [r for r in [bind, *mirror] if r]
        if roots:
            subprocess.run(
                ["git", "-C", str(monet), "clean", "-fd", "--", *roots],
                check=False, capture_output=True, text=True,
            )

    def _stop_for_sandbox(self, i: int, outcome, breach: str | None) -> bool:
        if breach == "deny":
            outcome.reason = "sandbox_breach"
            outcome.reverted = True
            self._rollback_proposer_tree()
            self._write_decision(i, "reject sandbox_breach")
            self._persist_iteration_outcome(
                outcome, stage="guard", outcome_name="sandbox_breach",
            )
            return True
        if breach == "unavailable":
            outcome.reason = "sandbox unavailable"
            self._write_decision(i, "reject sandbox_unavailable")
            self._persist_iteration_outcome(
                outcome, stage="guard", outcome_name="sandbox_unavailable",
            )
            return True
        if breach == "ineffective":
            outcome.reason = "sandbox_not_effective"
            outcome.reverted = True
            self._rollback_proposer_tree()
            self._write_decision(i, "reject sandbox_not_effective")
            self._persist_iteration_outcome(
                outcome, stage="guard", outcome_name="sandbox_not_effective",
            )
            return True
        if breach == "unaudited":
            outcome.reason = "sandbox_unaudited"
            self._write_decision(i, "reject sandbox_unaudited")
            self._persist_iteration_outcome(
                outcome, stage="guard", outcome_name="sandbox_unaudited",
            )
            return True
        if breach == "missing_instruction":
            outcome.reason = "missing_instruction"
            self._write_decision(i, "reject missing_instruction")
            self._persist_iteration_outcome(
                outcome, stage="analyze", outcome_name="missing_instruction",
            )
            return True
        return False

    def _record_implement_output(self, i: int, implement, *, retry: bool) -> None:
        kind = "implement_retry_output" if retry else "implement_output"
        self._save_prompt(i, kind, getattr(implement, "text", None) or "")

    def _sandboxed_review(self, i: int, outcome, pre_iter_sha: str) -> bool:
        """Step 3 under ``proposer_sandbox``. True: the iteration stops (a sandbox breach).

        The review stage runs in the sandbox, which has no .git, so a review agent cannot
        commit. Env and skill nodes commit the staged scope here instead; code nodes keep the
        review stage, retried once on a timeout with the diff only."""
        self._stage_allowed_scope()
        if self._is_env_node() or not self._is_code_node():
            kind = "env" if self._is_env_node() else "skill"
            self.log.info("review: disabled for %s nodes", kind)
            outcome.review_error = f"review: disabled for {kind} nodes"
            outcome.review_duration_ms = 0
            self._commit_staged_scope(i)
            return False
        review_prompt = self._render_review_prompt(i, pre_iter_sha)
        self._save_prompt(i, "review", review_prompt)
        review_started = time.monotonic()
        review, breach = self._run_proposer(
            i, "review", review_prompt,
            plan_mode=False, timeout_s=self.cfg.review_timeout_s,
            log_name=f"iter_{i}_review.log",
        )
        if self._stop_for_sandbox(i, outcome, breach):
            return True
        if review is not None and self._review_is_timeout(review.error):
            self.log.info("review timed out; retry once at 300s with the diff only")
            self._stage_allowed_scope()
            review, breach = self._run_proposer(
                i, "review_retry", self._review_diff_only_prompt(pre_iter_sha),
                plan_mode=False, timeout_s=300,
                log_name=f"iter_{i}_review_retry.log",
            )
            if self._stop_for_sandbox(i, outcome, breach):
                return True
        if review is None:
            return False
        outcome.review_duration_ms = int((time.monotonic() - review_started) * 1000)
        if self._review_is_timeout(review.error):
            self.log.info("review: skipped (timeout)")
            outcome.review_error = "review: skipped (timeout)"
            self._stage_allowed_scope()
            self._commit_staged_scope(i)
        else:
            outcome.review_error = review.error
            if review.error:
                self.log.warning("review reported error: %s (continuing)", review.error)
        self.log.info(
            "review finished in %.1fs (timeout=%s, error=%s)",
            outcome.review_duration_ms / 1000,
            outcome.review_timed_out,
            outcome.review_error or "none",
        )
        return False

    def _review_is_timeout(self, error: str | None) -> bool:
        err = (error or "").lower()
        return "timed out" in err or "timeout after" in err

    def _allowed_scope_roots(self) -> list[str]:
        """Directories this node may add: an env or code node's ``lane_scope`` ``allow``
        prefixes, else the evolvee's skill-path markers that name a directory."""
        if self._is_env_node() or self._is_code_node():
            scope = self._lane_scope("env" if self._is_env_node() else "code")
            raw = list(scope.get("allow") or [])
        else:
            raw = [m for m in generalization._surface_paths("DARWINX_GATE_SKILL_PATH_MARKERS", ())
                   if m.endswith("/") and not m.startswith("/")]
            if not raw and self._skill_root():
                raw = [self._skill_root()]
        roots: list[str] = []
        for part in raw:
            root = str(part).strip().strip("/")
            if root and root not in roots:
                roots.append(root)
        return roots

    def _stage_allowed_scope(self) -> None:
        """Stage every file under the allowed scope, including new untracked files. A code
        node's ``deny`` prefixes are unstaged again."""
        if self.__dict__.get("worktree") is None:
            return
        monet = Path(self.worktree.monet_dir)
        roots = [r for r in self._allowed_scope_roots() if (monet / r).is_dir()]
        if not roots:
            return
        proc = subprocess.run(
            ["git", "-C", str(monet), "add", "--", *roots],
            capture_output=True,
            text=True,
            check=False,
        )
        if self._is_code_node():
            deny = [p.strip("/") for p in self._lane_scope("code").get("deny") or []]
            if deny:
                subprocess.run(
                    ["git", "-C", str(monet), "reset", "-q", "--", *deny],
                    capture_output=True,
                    text=True,
                    check=False,
                )
        self.log.info("staged allowed scope %s rc=%s", ",".join(roots), proc.returncode)

    def _commit_staged_scope(self, iteration: int) -> None:
        """Commit the index when review did not. Empty index is a no-op."""
        if self.__dict__.get("worktree") is None:
            return
        monet = str(self.worktree.monet_dir)
        quiet = subprocess.run(
            ["git", "-C", monet, "diff", "--cached", "--quiet"],
            capture_output=True,
            text=True,
            check=False,
        )
        if quiet.returncode == 0:
            return
        msg = (
            f"Keep the iteration {iteration} edit under the allowed scope.\n\n"
            "The review step did not commit these files.\n"
        )
        proc = subprocess.run(
            ["git", "-C", monet, "commit", "-m", msg],
            capture_output=True,
            text=True,
            check=False,
        )
        self.log.info("scope commit rc=%s", proc.returncode)
        if proc.returncode != 0:
            self.log.info("scope commit stderr: %s", (proc.stderr or "")[:300])

    def _review_diff_only_prompt(self, base: str) -> str:
        """Second review: the diff, with no transcript and no log paths."""
        monet = str(self.worktree.monet_dir)
        diff = subprocess.run(
            ["git", "-C", monet, "diff", base],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        staged = subprocess.run(
            ["git", "-C", monet, "diff", "--cached"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        body = (diff + "\n" + staged).strip()
        if len(body) > 60000:
            body = body[:60000] + "\n...[diff truncated]"
        return (
            "Review this diff only. Do not read transcripts or logs.\n"
            "Commit it if it stays inside the allowed scope.\n\n"
            + (body or "(empty diff)")
        )

    def _write_seen(self, base: str) -> None:
        """SEEN.json = the parent's (at ``base``) + this pipeline's entries; HELDOUT.json frozen
        from the config (first child), inherited, or appended once (R46). Committed together.

        A proposer change to either file is recorded (``_seen_lint`` rejects the iteration) and
        overwritten. The consistency check against the prompt runs on what was written."""
        from .lineage_files import show_at
        lf = self._lineage_files()
        self._seen_tamper = False
        self._seen_gaps = []
        if self.worktree is None:
            return
        monet = Path(self.worktree.monet_dir)
        rel, held_rel = lf.seen_rel, lf.heldout_rel
        try:
            for item in lf.files:
                before = show_at(monet, base, item)
                now = show_at(monet, "HEAD", item)
                if now is not None and now != before:
                    self._seen_tamper = True
            if self.__dict__.get("_lineage_tamper"):
                self._seen_tamper = True
            inherited = lf.parse(show_at(monet, base, rel))
            data = lf.merge(inherited, list(self.__dict__.get("_seen_pending") or []))
            path = monet / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(lf.dumps(data), encoding="utf-8")
            held_before = show_at(monet, base, held_rel)
            held_path = monet / held_rel
            append = list((self.__dict__.get("_heldout_plan") or {}).get("append") or [])
            source = str(self.cfg.lineage_heldout_source or "config")
            record = [{"tasks": sorted(append), "at": getattr(getattr(self, "child_node", None), "id", None),
                       "source": source}] if append else []
            if held_before is not None and not append:
                held_path.write_text(held_before, encoding="utf-8")       # inherited unchanged
            elif held_before is not None:                                 # R46: the one append
                held = lf.parse_heldout(held_before)
                held_path.write_text(lf.dumps_heldout(
                    list(held["tasks"]) + append, frozen_at=held["frozen_at"], source=held["source"],
                    appended=list(held.get("appended") or []) + record), encoding="utf-8")
            elif self.cfg.lineage_heldout_tasks or append:
                held_path.write_text(lf.dumps_heldout(
                    list(self.cfg.lineage_heldout_tasks or []) + append,
                    frozen_at=getattr(getattr(self, "parent_node", None), "id", None),
                    source=source, appended=record,
                ), encoding="utf-8")
            elif held_path.exists():
                held_path.unlink()
            self._seen_gaps = lf.missing(
                data, list(self.__dict__.get("_failing_pieces") or []),
                list(self.__dict__.get("_skill_teacher_tasks") or []),
                list(self.__dict__.get("_self_contrast_pieces") or []),
            ) + lf.missing_exposure(data, list(self.__dict__.get("_sandbox_exposure") or []))
            self._seen_gaps = list(dict.fromkeys(self._seen_gaps))
            paths = [rel] + ([held_rel] if held_path.exists() or held_before is not None else [])
            subprocess.run(["git", "-C", str(monet), "add", "-A", "--", *paths], capture_output=True, text=True, check=False)
            quiet = subprocess.run(["git", "-C", str(monet), "diff", "--cached", "--quiet", "--", *paths],
                                   capture_output=True, text=True, check=False)
            if quiet.returncode != 0:
                done = subprocess.run(
                    ["git", "-C", str(monet), "commit", "-m",
                     f"Record the tasks this node's prompts and sandboxes saw ({rel}).\n", "--", *paths],
                    capture_output=True, text=True, check=False,
                )
                self.log.info("seen commit rc=%s (%d tasks)", done.returncode, len(data))
                if done.returncode != 0:
                    self._seen_gaps = ["commit_failed"]
        except Exception as exc:  # noqa: BLE001 — fail closed in _seen_lint
            self.log.error("SEEN.json not written: %s: %s", type(exc).__name__, exc)
            self._seen_gaps = [f"write_failed:{type(exc).__name__}"]

    def _seen_lint(self) -> tuple[list[str], list[str]]:
        """(reasons, details): proposer edits of the lineage files, and prompt content with no
        SEEN entry. Any reason rejects the iteration at Layer 2."""
        rel = self._lineage_files().seen_rel
        reasons: list[str] = []
        details: list[str] = []
        if self.__dict__.get("_seen_tamper"):
            reasons.append(f"{rel}: edited by the proposer (the pipeline owns it)")
            for path in sorted(self.__dict__.get("_lineage_tamper") or []):
                details.append(f"{path}: written by the proposer during a stage")
        gaps = list(self.__dict__.get("_seen_gaps") or [])
        if gaps:
            reasons.append(f"{rel}: {len(gaps)} prompt item(s) without a seen entry")
            details.extend(f"{rel}: missing {gap}" for gap in gaps)
        return reasons, details

    def _lineage_seen(self) -> dict[str, list[str]]:
        """R50-4: tasks any lineage node saw, rejected and stopped ones included (their SEEN
        commits were reset, so the HEAD SEEN.json does not hold them)."""
        try:
            from . import lineage_history as lh
            return lh.lineage_seen(self._results_root(), root_commit=self._lineage_root_commit(),
                                   repos=self._lineage_repos(), files=self._lineage_files())
        except Exception as exc:  # noqa: BLE001 — unknown is not unseen: refuse the append
            self.log.error("lineage SEEN unreadable: %s", exc)
            return {self._base_task(t): ["lineage SEEN unreadable"]
                    for t in (self.cfg.lineage_heldout_append or [])}

    def _heldout_pending(self) -> set[str]:
        """R46: pending held-out tasks (config), hidden from the proposer like held-out."""
        return {self._base_task(t) for t in (self.cfg.lineage_heldout_pending or [])}

    def _lineage_heldout(self) -> list[str]:
        """This node's held-out set: the inherited HELDOUT.json, else the config's."""
        from .lineage_files import show_at
        lf = self._lineage_files()
        if self.__dict__.get("worktree") is not None:
            try:
                held = lf.parse_heldout(show_at(Path(self.worktree.monet_dir), "HEAD", lf.heldout_rel))
            except Exception as exc:  # noqa: BLE001 — unreadable: exclude what the config says
                self.log.error("HELDOUT.json unreadable: %s", exc)
                held = None
            if held is not None:
                return list(held["tasks"])
        return [self._base_task(t) for t in (self.cfg.lineage_heldout_tasks or [])]

    def _proposer_excluded(self) -> set[str]:
        """Tasks that may reach the proposer nowhere as teachers, self-contrast pairs or lineage
        history rows: the lineage's held-out set, the pending held-out tasks (R46), the canaries
        and ``teacher_exclude`` (R47). Canaries are evaluated, never shown."""
        held = set(self._lineage_heldout())
        canaries = {self._base_task(t) for t in (self.cfg.guard_canary_tasks or [])}
        extra = {self._base_task(t) for t in (self.cfg.teacher_exclude or [])}
        return held | self._heldout_pending() | canaries | extra

    def _stop_for_heldout(self, i: int, outcome) -> bool:
        """Refuse an iteration whose held-out set does not line up (R27, R46).

        Accepted: no HELDOUT.json yet (the first child commit freezes the config's set, plus the
        configured append); an inherited set equal to the config's (plus, once, the configured
        append when none of it was seen by the lineage); an inherited set already equal to
        config + append. Refused: anything else (heldout_conflict); an append that is not a
        subset of pending; an append task already seen; a claimed or canary task that is
        held-out or pending."""
        from .lineage_files import show_at
        lf = self._lineage_files()
        base = self._base_task
        self._heldout_plan = {"append": []}
        wanted = {base(t) for t in (self.cfg.lineage_heldout_tasks or [])}
        pending = self._heldout_pending()
        append = {base(t) for t in (self.cfg.lineage_heldout_append or [])}

        def refuse(reason: str, detail: str) -> bool:
            self.log.error("%s: %s", reason, detail)
            outcome.reason = f"{reason}: {detail}"
            self._write_decision(i, f"reject {reason}")
            self._persist_iteration_outcome(outcome, stage="analyze", outcome_name=reason)
            return True

        if append - pending:
            return refuse("heldout_append_not_pending", " ".join(sorted(append - pending)))
        if self.worktree is None:
            return False
        monet = Path(self.worktree.monet_dir)
        held = lf.parse_heldout(show_at(monet, "HEAD", lf.heldout_rel))
        inherited = set(held["tasks"]) if held else set()
        roles = {base(t) for t in (self.claimed_tasks or [])} | \
            {base(t) for t in (self.cfg.guard_canary_tasks or [])}
        hidden = roles & (wanted | pending | inherited)
        if hidden:
            return refuse("heldout_claimed", " ".join(sorted(hidden)))
        if not wanted and not append:
            return False
        if held is None or inherited == wanted:
            todo = sorted(append - inherited)
        elif append and inherited == wanted | append:
            todo = []                                     # appended by an earlier node
        else:
            self.log.error("lineage_heldout_tasks %s (+ append %s) differ from the inherited %s %s",
                           sorted(wanted), sorted(append), lf.heldout_rel, held["tasks"])
            outcome.reason = "heldout_conflict"
            self._write_decision(i, "reject heldout_conflict")
            self._persist_iteration_outcome(outcome, stage="analyze", outcome_name="heldout_conflict")
            return True
        if todo:
            seen_data = lf.load_at(monet, "HEAD") or {}
            lineage = self._lineage_seen()                                   # R50-4
            already = sorted(t for t in todo if lf.is_seen(seen_data, t) or t in lineage)
            if already:
                for t in already:
                    self.log.error("heldout append: %s already seen: %s", t,
                                   "; ".join(lineage.get(t, [f"{lf.seen_rel} at HEAD"])[:3]))
                return refuse("heldout_append_seen", " ".join(already))
        self._heldout_plan = {"append": todo}
        return False

    def _write_decision(self, i: int, line: str) -> None:
        self._write_stage(f"iter_{i}_decision.txt", line)

    def _known_task_ids(self) -> set[str]:
        """Every task id this run names (claimed, canaries, subset, held-out, pending): what the
        lineage history masks in quoted lint text (R59)."""
        names = list(self.claimed_tasks or []) + list(self.cfg.guard_canary_tasks or []) + \
            list(self.cfg.subset_tasks or []) + list(self.cfg.lineage_heldout_tasks or []) + \
            list(self.cfg.lineage_heldout_pending or [])
        return {str(t) for t in names} | {self._base_task(t) for t in names}

    def _compute_lineage_history(self, i: int) -> None:
        """R44: the lineage history block (every evaluated node, in every campaign under the
        results root, whose parent commit is the lineage root commit or descends from it), led
        by the R68 "Tasks of this run" block. Never stops the iteration."""
        self._lineage_history_text, self._lineage_history_nodes = "", 0
        self._lineage_history_attempts = []
        if self.worktree is None or self._is_lane_node():
            return
        try:
            from . import lineage_history as lh
            root_commit = self._lineage_root_commit()
            canaries = {str(t) for t in (self.cfg.guard_canary_tasks or [])}
            hidden = self._proposer_excluded() - canaries                 # held-out + pending
            known = self._known_task_ids()
            attempts = lh.collect(self._results_root(), root_commit=root_commit,
                                  repos=self._lineage_repos(), sample_scores=self._job_scores,
                                  skill_pathspec=self._skill_pathspec(),
                                  exclude=[getattr(getattr(self, "child_node", None), "id", "")],
                                  hide=hidden, mark=canaries,             # R68: canaries' numbers only
                                  recompute_rows=self._recompute_rows(),  # R61/R68 (task_mean)
                                  mask=lambda text: lh.mask_task_ids(text, known))
            text, shown = lh.render(attempts, same_parent_commit=str(self.parent_node.commit_sha or ""))
            task_rows = [(str(t), "active") for t in (self.claimed_tasks or []) if str(t) not in hidden]
            task_rows += [(t, "canary") for t in sorted(canaries) if t not in hidden
                          and t not in {r[0] for r in task_rows}]
            tasks_text = lh.tasks_block(attempts, task_rows,
                                        lambda t: self._parent_ksample_scores(t)[0])     # R68 item 5
            if tasks_text:
                text = tasks_text + ("\n\n" + text if text else "")
        except Exception as exc:  # noqa: BLE001 — a missing history must not stop the iteration
            self.log.warning("lineage history unavailable: %s", exc)
            return
        self._lineage_history_text, self._lineage_history_nodes = text, shown
        self._lineage_history_attempts = lh.order(attempts, str(self.parent_node.commit_sha or ""))[:shown]
        self.log.info("lineage history: %d node(s), %d chars (root %s)", shown, len(text), root_commit[:12])

    def _recompute_rows(self):
        """R61/R68: the merged gate rows (mini-eval + the escalation jobs its gate record names,
        void samples left out) and the ``iter_<i>_gate.recomputed.txt`` verdict for the lineage
        history and the repair table: ``gate_recompute.recompute_rows`` on the benchmark's
        ``sample_scores``. Only under gate_basis=task_mean (its gate record names those jobs);
        otherwise None (the mini-eval rows)."""
        if self.cfg.gate_basis != "task_mean":
            return None
        from functools import partial

        from . import gate_recompute
        return partial(gate_recompute.recompute_rows, sample_scores=self.hooks.sample_scores)

    def _repair_panel(self) -> list[str] | None:
        """This run's active and canary tasks (None when the config names neither)."""
        tasks = [str(t) for t in list(self.cfg.subset_tasks or []) + list(self.cfg.guard_canary_tasks or [])]
        return tasks or None

    def _repair_plan(self) -> dict | None:
        """R52-2: the lineage-wide repair target on this base commit (``repair.find_target`` over
        every campaign state.db), or None (the node starts fresh). Logged either way."""
        if self.worktree is None or self._is_lane_node():
            return None
        from . import repair as repair_mod
        from .gate_units import claim_tolerance
        mode = self._gate_tolerance()
        try:
            target, why = repair_mod.find_target(
                self._results_root(), base_commit=str(self.parent_node.commit_sha or ""),
                parent_scores_of=lambda t: self._parent_ksample_scores(t)[0],
                tol_of=lambda parent: claim_tolerance(parent, mode), margin=_regression_margin(),
                sample_scores=self._job_scores,
                exclude=[getattr(self.child_node, "id", "")],
                panel=self._repair_panel(),        # R52-2 addendum
                recompute_rows=self._recompute_rows())                     # R61/R68 (task_mean)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("repair plan unreadable: %s", exc)
            return None
        self.log.info("repair: %s", why if target else f"none ({why})")
        if target is None:
            return None
        monet = str(self.worktree.monet_dir)
        tried = target["tried"]

        def have() -> bool:
            return subprocess.run(["git", "-C", monet, "cat-file", "-e", f"{tried}^{{commit}}"],
                                  capture_output=True, check=False).returncode == 0

        if not have():   # another campaign's worktree: the commit is in the local origin
            subprocess.run(["git", "-C", monet, "fetch", "-q", "origin", tried], capture_output=True, check=False)
        if not have():
            self.log.warning("repair child of %s: commit %s not found; fresh child",
                             target["node"][:8], tried[:12])
            return None
        return target

    def _setup_repair_child(self) -> None:
        """R52: start from the near-miss node's skill files (uncommitted, so the whole diff vs the
        base is scanned and gated against the BASE), mark the child, build the prompt block."""
        self._repair_text, self._repair_plan_data = "", None
        plan = self._repair_plan()
        if plan is None:
            return
        monet = str(self.worktree.monet_dir)
        base = str(self.parent_node.commit_sha or "HEAD")

        def git(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(["git", "-C", monet, *args], capture_output=True, text=True, check=False)

        changed = git("diff", "--name-status", base, plan["tried"], "--", self._skill_pathspec()).stdout
        for line in changed.splitlines():
            status, _, path = line.partition("\t")
            if status.startswith("D"):
                git("rm", "-q", "--", path)
            elif path:
                git("checkout", plan["tried"], "--", path)
        from .repair import ensure_notes_column
        try:
            ensure_notes_column(self.conn)
            row = self.conn.execute("SELECT notes FROM nodes WHERE id = ?", (self.child_node.id,)).fetchone()
            notes = json.loads((row[0] if row else None) or "{}")
        except Exception:  # noqa: BLE001
            notes = {}
        notes["repair_of"] = plan["node"]
        tree.update_node(self.conn, self.child_node.id, notes=json.dumps(notes))
        self._repair_plan_data = plan
        self._repair_text = self._repair_block(plan)
        self.log.info("repair child of %s for %s", plan["node"][:8], " ".join(plan["tasks"]))

    def _repair_block(self, plan: dict) -> str:
        """The rejected node's gate (or subset-final) table and skill diff, and the instruction."""
        from . import lineage_history as lh
        tasks = list(plan["tasks"])
        diff = lh._skill_diff([str(self.worktree.monet_dir)], str(self.parent_node.commit_sha or ""),
                              plan["tried"], self._skill_pathspec())
        final = plan.get("source") == "final reject"                     # R71
        parts = [
            f"### Repair child of {plan['node'][:8]}",
            f"The previous node on this base ({plan['node'][:8]}) raised a claimed task but was rejected "
            + ("by its subset final eval (after the gate kept it) " if final else "")
            + f"because {' and '.join(tasks)} dropped. Its skill changes are already in your working "
            f"tree (diff below). Make the minimal change that restores {' and '.join(tasks)} without "
            "losing the active gains. The gate is unchanged and compares against the base.",
            ("Subset final of that node" if final else "Gate of that node")
            + " (mean (passes/samples found)):\n" + lh._table(plan["gate"], roles=True),
        ]
        if diff:
            parts.append("Its skill diff vs the base:\n```diff\n" + diff.rstrip() + "\n```")
        self._repair_pieces = []
        # The broken tasks' failing child samples and the base's passing ones (repair traces).
        child_rows = {t: [r for r in self._job_sample_rows(plan.get("mini_job"), t) if r[2] <= 0.99][:2]
                      for t in tasks}
        base_rows = {t: [r for r in self._parent_samples_and_job(t)[0] if r[2] > 0.99][:1] for t in tasks}
        try:
            text, record = self._traces_hook("repair", tasks=tasks, child_rows=child_rows, base_rows=base_rows)
        except Exception as exc:  # noqa: BLE001 — the block stands without its traces
            self.log.warning("repair traces unavailable: %s", exc)
            text, record = "", {}
        if text:
            parts.append(text.strip("\n"))
            self._repair_pieces = [p for p in record.get("pieces") or [] if isinstance(p, dict)]
        return "\n\n".join(parts)

    def _with_lineage_blocks(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Prompt-template slots ``lineage_history_block`` / ``repair_block`` when their switch is
        on; ``ctx`` unchanged otherwise."""
        if self.cfg.lineage_history:
            ctx["lineage_history_block"] = self.__dict__.get("_lineage_history_text") or ""
        if self.cfg.near_miss_repair:
            ctx["repair_block"] = self.__dict__.get("_repair_text") or ""
        return ctx

    def _append_lineage_blocks(self, i: int, prompt: str) -> str:
        """The analyze prompt plus the repair and lineage-history blocks a template did not
        already place through its ``{{ repair_block }}`` / ``{{ lineage_history_block }}`` slot."""
        blocks = []
        if self.cfg.near_miss_repair:
            blocks.append(self.__dict__.get("_repair_text") or "")
        if self.cfg.lineage_history:
            history = self.__dict__.get("_lineage_history_text") or ""
            self._save_prompt(i, "prior_attempts", history or "(none)")
            blocks.append(history)
        for block in blocks:
            if block and block not in prompt:
                prompt = prompt.rstrip("\n") + "\n\n" + block + "\n"
        return prompt

    # ─── Proposer evidence through the benchmark hooks (R10/R17/R24/R26/R36a/R39/R40/R45/R47/
    # R49-3/R54/R67/R68). Default hooks are no-ops and every trace block is off by default, so
    # with both the prompts, Layer 2 and the iteration are MAIN's.

    def _after_eval(self, stage: str, job_dir=None, **ctx: Any) -> None:
        """``hooks.after_eval`` (only when the benchmark overrides it): on ``job_dir``, or, with
        none given, on every job this pipeline has adjudicated (the parent's eval job and each
        iteration's mini-eval job, the set osworld-v2's ``_drop_intermediate_pngs`` walked).
        A hook that raises is logged; the run goes on."""
        if not self._hook_on("after_eval"):
            return
        if job_dir is not None:
            jobs = [Path(job_dir)]
        else:
            jobs = []
            parent = self.__dict__.get("parent_node")
            if parent is not None and getattr(parent, "job_log_path", None):
                jobs.append(Path(parent.job_log_path))
            for outcome in self.__dict__.get("iterations") or []:
                job = getattr(outcome, "mini_eval_job_dir", None)
                if job:
                    jobs.append(Path(job))
        for job in dict.fromkeys(jobs):
            try:
                self.hooks.after_eval(job, stage=stage, **ctx)
            except Exception as exc:  # noqa: BLE001 — housekeeping never stops the run
                self.log.warning("after_eval(%s, %s) failed: %s", stage, job, exc)

    def _hook_on(self, name: str) -> bool:
        """Whether the benchmark's hooks override ``name`` (a default hook is a no-op)."""
        from beagle.benchmarks.base import EvolveHooks
        return getattr(type(self.hooks), name, None) is not getattr(EvolveHooks, name, None)

    def _claimed_instructions(self) -> dict[str, str]:
        """task -> instruction text for the claimed tasks; "" where DarwinX does not know it
        (the benchmark's lint may look it up)."""
        known = dict(self.__dict__.get("_instructions") or {})
        return {str(t): str(known.get(str(t)) or "") for t in dict.fromkeys(self.claimed_tasks or [])}

    def _hook_edit_lint(self, diff_text: str, *, warn_only: bool = False) -> list:
        """``hooks.edit_lint`` on a diff: [] with the default hooks. A lint that raises is a
        violation (fail closed), except for the warn-only pass, which never rejects."""
        try:
            kwargs = {"warn_only": True} if warn_only else {}
            return list(self.hooks.edit_lint(diff_text or "", self._claimed_instructions(), **kwargs) or [])
        except Exception as exc:  # noqa: BLE001
            if warn_only:
                self.log.warning("edit_lint warn pass failed (ignored): %s", exc)
                return []
            return [generalization.Violation(kind="edit_lint_crashed", pattern=f"edit_lint crashed: {type(exc).__name__}: {exc}",
                                             file=None, line="")]

    @staticmethod
    def _lint_reason(v) -> str:
        """The rejection reason of a lint violation: file and rule, never the offending text."""
        if isinstance(v, str):
            return v
        file, pattern = getattr(v, "file", None), str(getattr(v, "pattern", "") or getattr(v, "kind", ""))
        return f"{file}: {pattern}" if file else pattern

    def _record_edit_lint(self, i: int, diff_text: str, lint: list) -> list[str]:
        """``iter_<i>_lint.txt`` (reasons, then the offending lines, then the inherited hits) and,
        when there are any, ``iter_<i>_lint_warnings.txt`` (warn-only findings) when the benchmark
        has an edit lint; returns the Layer-2 violation strings. The offending text stays in the
        report file, out of the reasons the proposer reads."""
        reasons = list(dict.fromkeys(self._lint_reason(v) for v in lint))
        details = list(dict.fromkeys(f"{getattr(v, 'file', None) or '-'}: {getattr(v, 'line', '')}"
                                     for v in lint if not isinstance(v, str) and getattr(v, "line", "")))
        warnings = [self._lint_reason(v) for v in self._hook_edit_lint(diff_text, warn_only=True)]
        if warnings:
            self.log.info("edit_lint WARN (not a reject): %s", "; ".join(warnings))
            self._write_stage(f"iter_{i}_lint_warnings.txt", "\n".join(warnings))
        self._skill_disclosures = warnings
        self._edit_lint = {"result": "reject" if reasons else "clean", "reasons": reasons,
                           "details": details, "warnings": warnings}
        self.log.info("edit_lint: %s", ("HARD-REJECT: " + "; ".join(reasons)) if reasons else "clean")
        self._write_lint_report(i)
        return [f"edit-lint: {r}" for r in reasons]

    def _write_files_written(self, i: int, base: str) -> None:
        """``iter_<i>_files.txt``: the files the iteration changed since ``base`` (committed, then
        uncommitted). Report only (gate_basis: task_mean): an error is logged, never raised."""
        try:
            monet = str(self.worktree.monet_dir)
            parts: list[str] = []
            for args in (
                ["git", "-C", monet, "diff", "--name-status", base, "HEAD"],
                ["git", "-C", monet, "status", "--porcelain"],
            ):
                proc = subprocess.run(args, capture_output=True, text=True, check=False)
                parts.append("$ " + " ".join(args))
                parts.append((proc.stdout or "").strip() or "(none)")
            self._write_stage(f"iter_{i}_files.txt", "\n".join(parts))
        except Exception as exc:  # noqa: BLE001 — a report must never stop the iteration
            self.log.warning("files written report failed: %s", exc)

    def _write_layer2_report(self, i: int, violations) -> None:
        """``iter_<i>_layer2.txt``: "clean", or the Layer-2 violations as the proposer reads them.
        Report only (gate_basis: task_mean): an error is logged, never raised."""
        try:
            if not violations:
                self._write_stage(f"iter_{i}_layer2.txt", "clean")
                return
            self._write_stage(f"iter_{i}_layer2.txt",
                              generalization.format_violations_for_prompt(violations))
        except Exception as exc:  # noqa: BLE001 — a report must never stop the iteration
            self.log.warning("layer2 report failed: %s", exc)

    def _write_lint_report(self, i: int) -> None:
        inherited = list(self.__dict__.get("_inherited_lint") or [])
        tail = f"\ninherited lint hits: {len(inherited)}" + "".join(
            f"\ninherited {path}:{number} {kind}" for path, number, kind, _l in inherited)
        report = self.__dict__.get("_edit_lint")
        if not report:
            self._write_stage(f"iter_{i}_lint.txt", "not run" + tail)
            return
        body = "\n".join([str(report.get("result", ""))] + list(report.get("reasons") or [])
                         + list(report.get("details") or []))
        self._write_stage(f"iter_{i}_lint.txt", body + tail)

    def _skill_files(self) -> list[tuple[str, Path]]:
        """(relative path, file) of the evolvee's ``<skill root>/*/SKILL.md`` at the worktree."""
        if self.worktree is None:
            return []
        monet = Path(self.worktree.monet_dir)
        root = self._skill_root()
        base = monet / root if root else monet
        return [(str(path.relative_to(monet)), path) for path in sorted(base.glob("*/SKILL.md"))]

    # ── campaign record and skill disclosure (lineage_history) ───────────────────────────

    @staticmethod
    def _git_head(repo: Path) -> str:
        """``git rev-parse HEAD`` of ``repo``; "" when it cannot be read."""
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return (proc.stdout or "").strip() if proc.returncode == 0 else ""

    def _campaign_record(self) -> dict:
        """Identity of this node: the teacher traces it was shown, its edit lint, its skill files'
        hashes, the evolvee and DarwinX commits, the prompt overlay's hash, the evolver model and
        the traces disclosed beside its skills."""
        import hashlib

        teachers: Any = [{"task": str(task), "trace_path": str(path)}
                         for task, path in self.__dict__.get("_skill_teacher_files") or []]
        skills = {}
        for rel, path in self._skill_files():
            try:
                skills[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                continue
        prompt_dir = self.cfg.prompt_dir or ""
        prompt_sha = ""
        if prompt_dir:
            blob = hashlib.sha256()
            for path in sorted(Path(prompt_dir).expanduser().glob("*")):
                if path.is_file():
                    blob.update(path.name.encode())
                    blob.update(b"\0")
                    blob.update(hashlib.sha256(path.read_bytes()).digest())
            prompt_sha = blob.hexdigest()
        evolvee = ""
        if self.worktree is not None:
            evolvee = self._git_head(Path(self.worktree.monet_dir))
        child = self.__dict__.get("child_node")
        if not evolvee and child is not None:
            evolvee = child.commit_sha or ""
        provenance = list(self.__dict__.get("_skill_provenance") or [])
        warnings = list(self.__dict__.get("_skill_disclosures") or [])
        return {
            "teacher": teachers or "none",
            "edit_lint": self.__dict__.get("_edit_lint") or {"result": "not_run", "reasons": []},
            "skill_sha256": skills,
            "evolvee_commit": evolvee,
            "plugin_commit": self._git_head(Path(__file__).resolve().parents[5]),
            "prompt_dir_sha": prompt_sha,
            "evolver_model": self.cfg.cursor_model,
            "skill_disclosures": provenance + [w for w in warnings if w not in provenance],
        }

    def _stamp_campaign_record(self) -> None:
        """Write the campaign record onto the node (``nodes.notes``, merged over what is there)
        and its eval rows' metadata. lineage_history only (it adds ``nodes.notes`` to a state.db
        without it). A failure is logged, never raised."""
        if not self.cfg.lineage_history:
            return
        node = self.__dict__.get("child_node") or self.__dict__.get("parent_node")
        if node is None:
            return
        try:
            from .repair import ensure_notes_column
            record = self._campaign_record()
            ensure_notes_column(self.conn)
            row = self.conn.execute("SELECT notes FROM nodes WHERE id = ?", (node.id,)).fetchone()
            try:
                prev = json.loads((row[0] if row else None) or "{}")
            except (json.JSONDecodeError, TypeError):
                prev = {}
            notes = {**(prev if isinstance(prev, dict) else {}), **record}
            tree.update_node(self.conn, node.id, notes=json.dumps(notes))
            rows = self.conn.execute(
                "SELECT id, metadata_json FROM node_evals WHERE campaign = ? AND node_id = ?",
                (self.cfg.campaign, node.id),
            ).fetchall()
            for eval_id, meta_json in rows:
                try:
                    meta = json.loads(meta_json or "{}")
                except json.JSONDecodeError:
                    meta = {}
                meta["campaign_record"] = record
                self.conn.execute("UPDATE node_evals SET metadata_json = ? WHERE id = ?",
                                  (json.dumps(meta), eval_id))
            self.conn.commit()
            self.log.info("campaign record on %s lint=%s teacher=%s", node.id,
                          (record.get("edit_lint") or {}).get("result"),
                          "none" if record.get("teacher") == "none" else "set")
        except Exception as exc:  # noqa: BLE001 — bookkeeping must never break the pipeline
            self.log.warning("campaign record stamp failed: %s", exc)

    def _skill_disclosure_records(self) -> list[tuple[str, str]]:
        """(task, trace path) of every trace this skill node was given, sorted, one per path:
        the pieces and teacher files the benchmark's ``proposer_traces`` reported as included in
        this iteration's prompts, and the claimed tasks' sample traces (``sample_scores``) in the
        parent's and its ancestors' eval jobs."""
        found: list[tuple[str, str]] = []
        for item in self.__dict__.get("_failing_pieces") or []:
            if isinstance(item, dict) and item.get("included") and item.get("traj"):
                found.append((self._base_task(item.get("task")), str(item["traj"])))
        for key in ("_self_contrast_pieces", "_repair_pieces"):
            for item in self.__dict__.get(key) or []:
                if isinstance(item, dict) and item.get("included", True) and item.get("traj"):
                    found.append((self._base_task(item.get("task")), str(item["traj"])))
        for task, path in self.__dict__.get("_skill_teacher_files") or []:
            if path:
                found.append((self._base_task(task), str(path)))
        claimed = [str(t) for t in self.claimed_tasks or []]
        for job in self._ancestor_job_paths():
            for task in claimed:
                for row in self._job_sample_rows(job, task):
                    if row[3] and Path(row[3]).is_file():
                        found.append((task, row[3]))
        out: dict[str, str] = {}
        for task, path in found:
            out.setdefault(path, str(task))
        return sorted(((task, path) for path, task in out.items()), key=lambda item: (item[0], item[1]))

    def _write_skill_disclosure(self, base: str) -> None:
        """Write the traces this skill node was given to a PROVENANCE.json beside every skill file
        it changed since ``base`` and commit them. Never touches a skill file; the sidecar is
        lineage bookkeeping (``LineageFiles``), so the diff scans skip it and nothing injects it.
        lineage_history only; never on a lane node. A failure is logged, never raised."""
        self._skill_provenance = []
        if self.worktree is None:
            return
        try:
            records = self._skill_disclosure_records()
            self._skill_provenance = [f"provenance: {task} {path}" for task, path in records]
            if not records:
                return
            monet = Path(self.worktree.monet_dir)
            listed = subprocess.run(["git", "-C", str(monet), "diff", "--name-only", base, "HEAD"],
                                    capture_output=True, text=True, check=False)
            skills = {rel for rel, _path in self._skill_files()}
            lf = self._lineage_files()
            payload = lf.dumps_provenance(records)
            changed: list[str] = []
            for name in dict.fromkeys((listed.stdout or "").splitlines()):
                rel = lf.provenance_rel(name) if name in skills else None
                if rel is None:
                    continue
                dest = monet / rel
                if dest.is_file() and dest.read_text(encoding="utf-8") == payload:
                    continue
                dest.write_text(payload, encoding="utf-8")
                changed.append(rel)
            self.log.info("skill provenance files: %s", ", ".join(changed) or "none")
            if not changed:
                return
            added = subprocess.run(["git", "-C", str(monet), "add", "--", *changed],
                                   capture_output=True, text=True, check=False)
            if added.returncode != 0:
                self.log.warning("skill provenance add failed: %s", (added.stderr or "")[:200])
                return
            committed = subprocess.run(["git", "-C", str(monet), "commit", "-m",
                                        "Record skill provenance beside the skill.\n"],
                                       capture_output=True, text=True, check=False)
            self.log.info("skill provenance commit rc=%s", committed.returncode)
            if committed.returncode != 0:
                self.log.info("skill provenance stderr: %s", (committed.stderr or "")[:300])
        except Exception as exc:  # noqa: BLE001 — bookkeeping must never break the iteration
            self.log.warning("skill provenance failed: %s", exc)

    def _inherited_lint_hits(self) -> list[tuple[str, int, str, str]]:
        """R40: (file, line number, kind, line) of every parent skill line the benchmark's
        ``edit_lint`` would reject if it were added (the worktree is still at the parent before
        analyze). The same lint, one line at a time. Logged and shown; never a reject."""
        if not self._hook_on("edit_lint") or self.worktree is None or self._is_lane_node():
            return []
        hits: list[tuple[str, int, str, str]] = []
        instructions = self._claimed_instructions()
        try:
            for rel, path in self._skill_files():
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    diff = f"diff --git a/{rel} b/{rel}\n--- a/{rel}\n+++ b/{rel}\n@@ -0,0 +1 @@\n+{line}\n"
                    found = self.hooks.edit_lint(diff, instructions) or []
                    for kind in dict.fromkeys(str(getattr(v, "kind", "") or "lint") for v in found):
                        hits.append((rel, number, kind, line))
        except Exception as exc:  # noqa: BLE001 — a missing hint must not stop the iteration
            self.log.warning("inherited lint scan failed: %s", exc)
            return []
        self.log.info("inherited lint hits: %d", len(hits))
        for rel, number, kind, _line in hits:
            self.log.info("inherited lint hit %s:%d %s", rel, number, kind)
        return hits

    def _lint_rules_text(self) -> str:
        """R39 ``hooks.lint_rules_text`` (the rules the edit lint enforces) plus, R40, the parent
        lines that already break them. "" with the default hooks."""
        text = ""
        if self._hook_on("lint_rules_text") and self.worktree is not None:
            try:
                text = str(self.hooks.lint_rules_text(Path(self.worktree.monet_dir)) or "")
            except Exception as exc:  # noqa: BLE001
                self.log.warning("lint_rules_text failed: %s", exc)
        hits = list(self.__dict__.get("_inherited_lint") or [])
        if hits:
            kinds = ", ".join(dict.fromkeys(kind for _f, _n, kind, _l in hits))
            listed = "\n".join(f"- {f}:{n} ({kind}): {line.strip()}" for f, n, kind, line in hits)
            extra = (f"The current skill files already break the lint ({kinds}) in these lines:\n"
                     f"{listed}\nRewrite those lines in task-independent words in this iteration; "
                     "leaving them unchanged is fine only if you do not edit them.")
            text = text + ("\n\n" if text else "") + extra
        return text

    def _claimed_apps(self) -> dict[str, list[str]]:
        """R10: claimed task -> its skill areas (``hooks.related_apps``); tasks with none left out."""
        out: dict[str, list[str]] = {}
        for task in dict.fromkeys(self.claimed_tasks or []):
            try:
                apps = [str(a) for a in (self.hooks.related_apps(str(task)) or []) if str(a)]
            except Exception as exc:  # noqa: BLE001
                self.log.warning("related_apps(%s) failed: %s", task, exc)
                apps = []
            if apps:
                out[str(task)] = apps
        return out

    def _claimed_apps_block(self, claimed_apps: dict[str, list[str]]) -> str:
        if not claimed_apps:
            return ""
        root = self._skill_root()
        where = f"`{root}/<area>/SKILL.md`" if root else "`<area>/SKILL.md`"
        lines = [(f"Related skill areas of the claimed tasks (each claimed task needs a {where} "
                  "for at least one of its areas):")]
        lines += [f"- {task}: {', '.join(apps)}" for task, apps in claimed_apps.items()]
        return "\n".join(lines)

    def _skill_coverage_gap(self) -> list[tuple[str, list[str]]]:
        """R10: claimed tasks none of whose skill areas holds a SKILL.md after implement."""
        claimed_apps = self._claimed_apps()
        if not claimed_apps or self.worktree is None:
            return []
        present = {Path(rel).parent.name for rel, _p in self._skill_files()}
        return [(task, apps) for task, apps in claimed_apps.items() if not set(apps) & present]

    def _format_missing_skills(self, gap: list[tuple[str, list[str]]]) -> str:
        root = self._skill_root()
        where = f"{root}/<area>/SKILL.md" if root else "<area>/SKILL.md"
        lines = [(f"Skill coverage check failed. Every claimed task needs {where} for at least one "
                  "of its related areas. Missing:")]
        lines += [f"- {task}: {', '.join(apps)}" for task, apps in gap]
        return "\n".join(lines)

    def _with_evidence_context(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Template slots for the hook-driven blocks (a template that does not use one ignores
        it): ``lint_rules_block``, ``claimed_apps_block``, ``allowed_skill_dirs``, and empty
        ``lineage_history_block`` / ``repair_block`` when their switch left them unset."""
        claimed_apps = self._claimed_apps()
        ctx["lint_rules_block"] = self._lint_rules_text()
        ctx["claimed_apps_block"] = self._claimed_apps_block(claimed_apps)
        ctx["allowed_skill_dirs"] = list(dict.fromkeys(a for apps in claimed_apps.values() for a in apps))
        ctx.setdefault("lineage_history_block", "")
        ctx.setdefault("repair_block", "")
        return ctx

    def _append_unplaced(self, prompt: str, ctx: dict[str, Any]) -> str:
        """The prompt plus the lint rules and the related skill areas, when non-empty and the
        template did not place them (R36a: a rule that rejects proposer output is shown)."""
        for key in ("lint_rules_block", "claimed_apps_block"):
            block = str(ctx.get(key) or "")
            if block and block not in prompt:
                prompt = prompt.rstrip("\n") + "\n\n" + block + "\n"
        return prompt

    # Sample rows: (task, sample, score, trace path), read through hooks.sample_scores(samples=True).

    def _job_sample_rows(self, job, task: str, *, crash_counts: bool = False) -> list[tuple[str, str, float, str]]:
        """``task``'s samples in one job, void ones left out (R27); an agent-crash sample is
        left out too unless ``crash_counts`` (R68: a measured failure)."""
        if not job or not Path(job).is_dir():
            return []
        try:
            got = self.hooks.sample_scores(job, samples=True) or {}
        except Exception as exc:  # noqa: BLE001
            self.log.warning("sample rows of %s unreadable: %s", job, exc)
            return []
        rows: list[tuple[str, str, float, str]] = []
        for key, samples in got.items():
            if self._base_task(key) != self._base_task(task):
                continue
            for s in samples or []:
                if not isinstance(s, dict) or s.get("void") or (s.get("crash") and not crash_counts):
                    continue
                try:
                    rows.append((str(task), str(s["sample"]), float(s["score"]), str(s.get("trace") or "")))
                except (KeyError, TypeError, ValueError):
                    continue
        return rows

    def _void_samples(self, job, task: str) -> list[str]:
        """R68: "<sample> (<why>)" for ``task``'s void or agent-crash samples in ``job``."""
        if not job or not Path(job).is_dir():
            return []
        try:
            got = self.hooks.sample_scores(job, samples=True) or {}
        except Exception:  # noqa: BLE001
            return []
        return [f"{s.get('sample')} ({s.get('void') or 'agent crash'})"
                for key, samples in got.items() if self._base_task(key) == self._base_task(task)
                for s in samples or [] if isinstance(s, dict) and (s.get("void") or s.get("crash"))]

    def _node_job_paths(self, node) -> list[str]:
        jobs: list[str] = []
        if node is None:
            return jobs
        if getattr(node, "job_log_path", None):
            jobs.append(str(node.job_log_path))
        try:
            rows = self.conn.execute(
                "SELECT job_log_path FROM node_evals WHERE node_id = ? AND job_log_path IS NOT NULL",
                (node.id,),
            ).fetchall()
            jobs.extend(str(row[0]) for row in rows if row[0])
        except Exception as exc:  # noqa: BLE001 — no node_evals table: the node's own job only
            self.log.debug("node_evals of %s unreadable: %s", node.id, exc)
        return list(dict.fromkeys(jobs))

    def _ancestor_job_paths(self) -> list[str]:
        """Eval jobs of the parent and its ancestors."""
        jobs: list[str] = []
        node = self.parent_node
        seen: set[str] = set()
        while node is not None and node.id not in seen:
            seen.add(node.id)
            jobs.extend(self._node_job_paths(node))
            if not getattr(node, "parent_id", None):
                break
            node = tree.get_node(self.conn, node.parent_id)
        return list(dict.fromkeys(jobs))

    def _parent_samples_and_job(self, task: str) -> tuple[list[tuple[str, str, float, str]], str]:
        """The parent's samples of ``task``: its eval job with the most valid samples of it.
        Only the parent node's own jobs, never a teacher index; void samples left out (R27)."""
        best: list[tuple[str, str, float, str]] = []
        best_job = ""
        for job in self._node_job_paths(getattr(self, "parent_node", None)):
            rows = self._job_sample_rows(job, task)
            if len(rows) > len(best):
                best, best_job = rows, str(job)
        return best, best_job

    @staticmethod
    def _job_protocol(job: str) -> str | None:
        """What a job ran: model, agent and the scalar benchmark options of its run config
        (``run.beagle.json``, else ``run.json``). None without a readable config."""
        for name in ("run.beagle.json", "run.json"):
            try:
                data = json.loads((Path(job) / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            config = data.get("config") if isinstance(data, dict) else None
            if not isinstance(config, dict):
                continue
            options = ((config.get("benchmark") or {}).get("options")) or {}
            return json.dumps({
                "model": (config.get("model") or {}).get("name"),
                "agent": (config.get("agent") or {}).get("name"),
                "options": {k: v for k, v in options.items()
                            if isinstance(v, (str, int, float, bool)) or v is None},
            }, sort_keys=True)
        return None

    def _earlier_child_pass(self, task: str, parent_job: str, *, partial_above: float | None = None,
                            strictly_above: float | None = None):
        """R45: a passing sample of ``task`` from an earlier child of this lineage (rejected ones
        included), most recent child first, on the parent job's protocol. (task, sample, score,
        trace, child node id) or None. R54 ``partial_above``: instead the best non-passing sample
        over all such children scoring at least ``partial_above`` (and above ``strictly_above``)."""
        want = self._job_protocol(parent_job) if parent_job else None
        if not want:
            self.log.info("self-contrast %s: parent job has no run config; no child pass", task)
            return None
        from . import lineage_history as lh
        children = lh.lineage_child_jobs(
            self._results_root(), root_commit=self._lineage_root_commit(), repos=self._lineage_repos(),
            exclude=[getattr(getattr(self, "child_node", None), "id", "")])
        best = None
        for node_id, job in children:
            if partial_above is None:
                rows = [r for r in self._job_sample_rows(job, task) if r[2] > 0.99]
            else:
                rows = [r for r in self._job_sample_rows(job, task) if partial_above - 1e-9 <= r[2] <= 0.99
                        and (strictly_above is None or r[2] > strictly_above + 1e-9)]
            if not rows:
                continue
            if self._job_protocol(job) != want:
                self.log.info("self-contrast %s: child %s job ran another protocol; skipped", task, str(node_id)[:8])
                continue
            if partial_above is None:
                return rows[0] + (str(node_id)[:8],)
            top = max(rows, key=lambda r: r[2])
            if best is None or top[2] > best[2] + 1e-9:
                best = top + (str(node_id)[:8],)
        return best

    def _traces_hook(self, block: str, **ctx: Any) -> tuple[str, dict]:
        """``hooks.proposer_traces(block, ...)`` with the instructions and a record dict."""
        record: dict = {}
        text = self.hooks.proposer_traces(
            block, instructions=dict(self.__dict__.get("_instructions") or {}), record=record, **ctx) or ""
        return str(text), record

    def _self_contrast_trace_block(self) -> str:
        """R24 (``self_contrast_traces``): per claimed task, one passing and one failing sample
        side by side. The pass side is the parent's own; failing that an earlier lineage child's
        pass (R45); failing that the best partial child sample at least 0.10 above the parent
        mean and above every parent sample (R54). An agent-crash sample may be the failing side
        (R68). Held-out, pending, canary and excluded tasks are never paired."""
        self._self_contrast_pieces, self._self_contrast_block = [], ""
        self._self_contrast_no_pair = {}
        if not self.cfg.self_contrast_traces:
            return ""
        excluded = self._proposer_excluded()
        pairs = []
        for task in [str(t) for t in self.claimed_tasks or []]:
            if self._base_task(task) in excluded:
                self.log.error("self-contrast: excluded task %s is claimed; not paired", task)
                continue
            rows, job = self._parent_samples_and_job(task)
            passing = [r for r in rows if r[2] > 0.99]
            failing = [r for r in rows if r[2] <= 0.99]
            if not rows:
                self._self_contrast_no_pair[task] = "no valid parent sample"
            elif passing and not failing:
                crashed = [r for r in self._job_sample_rows(job, task, crash_counts=True) if r[2] <= 0.99]
                if crashed:
                    failing = crashed[:1]
                    self.log.info("self-contrast %s: failing side is an agent-crash sample %s", task, crashed[0][1])
                else:
                    void = self._void_samples(job, task)
                    self._self_contrast_no_pair[task] = (
                        f"parent passed every valid sample ({len(passing)}/{len(rows)})"
                        + (f"; its failing sample(s) are void: {', '.join(void)}" if void else ""))
            if passing and failing:
                pairs.append((passing[0], failing[0]))
                self.log.info("self-contrast %s: parent %d/%d", task, len(passing), len(rows))
            elif failing and not passing:
                try:
                    child = self._earlier_child_pass(task, job)
                    if child is None:
                        parent_mean = sum(r[2] for r in rows) / len(rows)
                        child = self._earlier_child_pass(task, job, partial_above=parent_mean + 0.10,
                                                         strictly_above=max(r[2] for r in rows))
                        if child is not None:
                            child = child + (parent_mean,)
                except Exception as exc:  # noqa: BLE001 — a missing pair must not stop analyze
                    self.log.warning("self-contrast %s: child pass lookup failed: %s", task, exc)
                    child = None
                if child is None:
                    self._self_contrast_no_pair[task] = (
                        f"parent 0/{len(rows)} and no earlier lineage child has a pass, or a partial "
                        "sample >= parent mean + 0.10 and above every parent sample, on this protocol")
                else:
                    pairs.append((child, failing[0]))
                    self.log.info("self-contrast %s: parent 0/%d, %s from earlier child %s (score %.3f)",
                                  task, len(rows), "partial" if len(child) > 5 else "pass", child[4], child[2])
        if not pairs:
            return ""
        block, record = self._traces_hook("self_contrast", pairs=pairs)
        self._self_contrast_pieces = list(record.get("pieces") or [])
        self._self_contrast_block = block
        return block

    def _failing_samples(self, task: str) -> list[tuple[str, str, float, str]]:
        """``task``'s samples at or below 0.99 in the parent's and its ancestors' eval jobs."""
        found: list[tuple[str, str, float, str]] = []
        seen: set[str] = set()
        for job in self._ancestor_job_paths():
            for row in self._job_sample_rows(job, task, crash_counts=True):
                if row[2] <= 0.99 and row[3] not in seen:
                    seen.add(row[3])
                    found.append(row)
        return found

    def _claimed_by_parent_mean(self) -> list[str]:
        """R49: claimed tasks by ascending parent mean (most headroom first); unknown last."""
        from .gate_units import pass_and_partial
        means: dict[str, float] = {}
        for task in [str(t) for t in self.claimed_tasks or []]:
            try:
                scores = self._parent_ksample_scores(task)[0]
            except Exception:  # noqa: BLE001 — order only
                scores = []
            means[task] = pass_and_partial(scores)[1] if scores else 2.0
        return sorted(means, key=lambda t: (means[t], t))

    def _failing_claimed_trace_block(self) -> str:
        """R3/R49-3 (``failing_claimed_traces``): the claimed tasks' failing samples, tasks in
        ascending parent mean, rendered by ``hooks.proposer_traces("failing")``. A hook that
        raises stops the analyze stage (the prompt could not be audited)."""
        self._failing_pieces, self._failing_block = [], ""
        if not self.cfg.failing_claimed_traces:
            return ""
        rows: list[tuple[str, str, float, str]] = []
        for task in [str(t) for t in self.claimed_tasks or []]:
            rows.extend(self._failing_samples(task))
        if not rows:
            return ""
        block, record = self._traces_hook("failing", rows=rows, task_order=self._claimed_by_parent_mean())
        self._failing_pieces = list(record.get("pieces") or [])
        self._failing_block = block
        if block:
            self.log.info("failing claimed traces: %d piece(s)", sum(1 for p in self._failing_pieces
                                                                     if p.get("included")))
        return block

    def _skill_teacher_block(self) -> str:
        """R26/R47 (``teacher_corpus``): passing episodes of other tasks from the teacher index,
        never a claimed task's own and never an excluded task, rendered by
        ``hooks.proposer_traces("teacher")``. A failure rejects the iteration (fail closed)."""
        self._teacher_block_failed = False
        self._skill_teacher_tasks, self._skill_teacher_files = [], []
        if not self.cfg.teacher_corpus:
            return ""
        try:
            from .teacher_supervision import load_corpus
            corpus = Path(str(self.cfg.teacher_corpus)).expanduser()
            text, record = self._traces_hook(
                "teacher", claimed=[str(t) for t in self.claimed_tasks or []], rows=load_corpus(corpus),
                corpus=corpus, self_only=str(self.cfg.teacher_sources or "self") != "all",
                exclude=sorted(self._proposer_excluded()))
        except Exception as exc:  # noqa: BLE001 — fail closed
            self.log.error("skill teachers failed: %s", exc)
            self._teacher_block_failed = True
            return ""
        self._skill_teacher_tasks = [str(t) for t in record.get("tasks") or []]
        self._skill_teacher_files = [(str(t), Path(p)) for t, p in record.get("files") or []]
        if self._skill_teacher_tasks:
            self.log.info("skill teachers: %s", " ".join(self._skill_teacher_tasks))
        return text

    def _evidence_blocks(self) -> str:
        """The teacher, failing-trace and self-contrast blocks of the analyze prompt, each ""
        unless its field is set (``teacher_corpus``, ``failing_claimed_traces``,
        ``self_contrast_traces``)."""
        if not (self.cfg.teacher_corpus or self.cfg.failing_claimed_traces
                or self.cfg.self_contrast_traces) or self._is_lane_node():
            return ""
        return self._skill_teacher_block() + self._failing_claimed_trace_block() + self._self_contrast_trace_block()

    def _stop_for_teacher_block(self, i: int, outcome) -> bool:
        if not self.__dict__.get("_teacher_block_failed"):
            return False
        outcome.reason = "teacher_block_failed"
        self._write_decision(i, "reject teacher_block_failed")
        self._persist_iteration_outcome(outcome, stage="analyze", outcome_name="teacher_block_failed")
        return True

    def _trace_stats_on(self) -> bool:
        return bool(self.cfg.failing_claimed_traces or self.cfg.self_contrast_traces
                    or self.cfg.teacher_corpus or self.cfg.lineage_history)

    def _write_trace_stats(self, i: int, prompt: str, analyze) -> bool:
        """``iter_<i>_trace_stats.txt``: ``hooks.proposer_traces("trace_stats")`` (what of each
        trace the analyze prompt held) plus, with ``lineage_history``, the history's size (R44).
        Nothing is written when both are empty. A hook that raises or text that cannot be written
        sets ``_trace_stats_failed`` (``_stop_for_trace_stats`` rejects: no audit)."""
        self._trace_stats_failed = False
        try:
            prompt_path = self.prompts_dir_path / f"iter_{i}_analyze.md"
            prompt_bytes = prompt_path.stat().st_size if prompt_path.is_file() else len((prompt or "").encode())
            usage = getattr(analyze, "usage", None)
            body, _record = self._traces_hook(
                "trace_stats", failing_text=self.__dict__.get("_failing_block") or "",
                failing_pieces=list(self.__dict__.get("_failing_pieces") or []),
                teacher_tasks=list(self.__dict__.get("_skill_teacher_tasks") or []),
                contrast_text=self.__dict__.get("_self_contrast_block") or "",
                contrast_pieces=list(self.__dict__.get("_self_contrast_pieces") or []),
                contrast_no_pair=dict(self.__dict__.get("_self_contrast_no_pair") or {}),
                prompt_bytes=prompt_bytes, usage=usage if isinstance(usage, dict) else {})
            if self.cfg.lineage_history:
                body = (body.rstrip("\n") + "\n" if body else "") + (
                    f"lineage_history chars={len(self.__dict__.get('_lineage_history_text') or '')} "
                    f"nodes={int(self.__dict__.get('_lineage_history_nodes') or 0)}\n")
            if not body:
                return False
            self._write_stage(f"iter_{i}_trace_stats.txt", body)
        except Exception as exc:  # noqa: BLE001 — fail closed in _stop_for_trace_stats
            self.log.error("trace stats not written: %s: %s", type(exc).__name__, exc)
            try:
                self._write_stage(f"iter_{i}_trace_stats.txt", f"trace stats failed: {type(exc).__name__}\n")
            except Exception as write_exc:  # noqa: BLE001 — the reject does not need the file
                self.log.error("trace stats failure not recorded: %s", write_exc)
            self._trace_stats_failed = True
            return False
        return True

    def _stop_for_trace_stats(self, i: int, outcome) -> bool:
        if not self.__dict__.get("_trace_stats_failed"):
            return False
        outcome.reason = "trace_stats_failed"
        self._write_decision(i, "reject trace_stats_failed")
        self._persist_iteration_outcome(outcome, stage="analyze", outcome_name="trace_stats_failed")
        return True

    def _write_tasks_report(self) -> None:
        """R44 B (``lineage_history``): ``hooks.tasks_report`` written to ``<run dir>/TASKS.json``
        and ``<results>/lineage_<root12>/TASKS.json``. Nothing when the hook returns nothing;
        never stops the run."""
        try:
            monet = str(self.worktree.monet_dir) if self.__dict__.get("worktree") else ""
            root_commit = self._lineage_root_commit()
            body = self.hooks.tasks_report(
                claimed=[str(t) for t in self.claimed_tasks or []],
                canaries=[str(t) for t in (self.cfg.guard_canary_tasks or [])],
                heldout=self._lineage_heldout(),
                teachers=[t for t, _p in (self.__dict__.get("_skill_teacher_files") or [])],
                extra_tasks=list(self.cfg.subset_tasks or []),
                parent_scores_of=lambda t: self._parent_ksample_scores(str(t))[0],
                results_root=self._results_root(), root_commit=root_commit, repo=monet)
            if not body:
                return
            tasks_of = body.get("tasks") if isinstance(body, dict) else None
            if isinstance(tasks_of, dict):
                for row in self.__dict__.get("_zero_rows") or []:             # R62: per sample
                    entry = tasks_of.get(row["task"])
                    if isinstance(entry, dict):
                        entry.setdefault("suspicious_zeros", []).append(dict(row))
            text = json.dumps(body, indent=2, sort_keys=True) + "\n"
            paths = [Path(self.cfg.reports_root) / "TASKS.json"]
            if root_commit:
                paths.append(self._results_root() / f"lineage_{root_commit[:12]}" / "TASKS.json")
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            self.log.info("TASKS.json written: %s", " ".join(str(p) for p in paths))
        except Exception as exc:  # noqa: BLE001
            self.log.warning("TASKS.json not written: %s", exc)

    def _render_analyze_prompt(self, i: int, input_logs: Path) -> str:
        assert self.worktree and self.parent_node
        task_trial_groups = self._task_trial_groups_for(self.claimed_tasks, input_logs)
        trials = [
            trial
            for group in task_trial_groups
            for trial in group["trials"]
        ]
        if not trials:
            # Fallback: still ask the agent to look at the job dir overall.
            trials = [{
                "task": task,
                "name": task,
                "dir": str(input_logs),
                "reward": 0.0,
                "transcript": "(see job dir)",
                "trajectory": "(see job dir)",
                "verifier_stdout": "(see job dir)",
                "reward_file": "(see job dir)",
                "trial_log": "(see job dir)",
            } for task in self.claimed_tasks]
            task_trial_groups = [{
                "task": task,
                "status": "unknown",
                "trial_count": 0,
                "passed_count": 0,
                "failed_count": 0,
                "job_dir": str(input_logs),
                "trials": [trial],
            } for task, trial in zip(self.claimed_tasks, trials)]

        if self.cfg.pipeline_kind == "regression_resolve":
            template = "regression_analyze.md"
        elif self._is_consolidate_node():
            # Rewrite node: both analyze.md (forbids deletion) and prune_analyze.md
            # (forbids touching pre-evolve code, demands a deletion-dominated diff)
            # would forbid what this node exists to do.
            template = "consolidate_analyze.md"
        elif self._is_prune_node():
            # Subtraction node: analyze.md forbids deletion outright, so a prune
            # must not read it.
            template = "prune_analyze.md"
        else:
            template = "analyze.md"
        if self._prompt_extras_on():
            return self._render_analyze_with_extras(i, template, trials, task_trial_groups)
        _analyze_prompt = cursor_agent.render_prompt(
            self._template_path(template),
            self._prompt_context(
                i,
                parent_commit=self.parent_node.commit_sha,
                trials=trials,
                task_trial_groups=task_trial_groups,
            ),
        )
        # Dual supervision INTO THE PROPOSER PROMPT (teacher SFT + self-contrast RL).
        # These were previously only reaching the GATE via analyze_digest_block; the
        # proposer never saw them. Append here so the proposer can actually use them.
        return _analyze_prompt + self._dual_supervision_block()

    def _prompt_extras_on(self) -> bool:
        """Whether the analyze / implement prompts take anything beyond MAIN's render (each term
        is a field or a benchmark hook that adds prompt text). With none of them on, the
        renderers run MAIN's code unchanged."""
        return bool(
            self.cfg.lineage_history or self.cfg.near_miss_repair
            or self.cfg.teacher_corpus or self.cfg.failing_claimed_traces
            or self.cfg.self_contrast_traces or self.cfg.prompt_dir
            or self._hook_on("edit_lint") or self._hook_on("lint_rules_text")
            or self._hook_on("related_apps")
            or self._is_lane_node()
            or self.cfg.proposer_sandbox
        )

    def _render_analyze_with_extras(self, i: int, template: str, trials: list,
                                    task_trial_groups: list) -> str:
        """``_render_analyze_prompt`` when :meth:`_prompt_extras_on`."""
        if self.cfg.pipeline_kind != "regression_resolve" and self._is_lane_node():
            template = self._lane_template()
        ctx = self._prompt_context(
            i,
            parent_commit=self.parent_node.commit_sha,
            trials=trials,
            task_trial_groups=task_trial_groups,
        )
        if self._is_lane_node():
            # A lane node reads its own template only: no skill evidence appended.
            return (cursor_agent.render_prompt(self._template_path(template), self._lane_context(ctx))
                    + self._sandbox_rules_block())
        if self.cfg.lineage_history or self.cfg.near_miss_repair:
            ctx = self._with_lineage_blocks(ctx)
        ctx = self._with_evidence_context(ctx)
        _analyze_prompt = cursor_agent.render_prompt(
            self._template_path(template),
            ctx,
        )
        if self.cfg.lineage_history or self.cfg.near_miss_repair:
            _analyze_prompt = self._append_lineage_blocks(i, _analyze_prompt)
        _analyze_prompt = self._append_unplaced(_analyze_prompt, ctx)
        # Dual supervision INTO THE PROPOSER PROMPT (teacher SFT + self-contrast RL).
        # These were previously only reaching the GATE via analyze_digest_block; the
        # proposer never saw them. Append here so the proposer can actually use them.
        return (_analyze_prompt + self._dual_supervision_block() + self._evidence_blocks()
                + self._sandbox_rules_block())

    def _dual_supervision_block(self) -> str:
        """Teacher (SFT) + self-contrast (RL) reference blocks for the claimed tasks,
        appended to the analyze prompt the PROPOSER reads. Env-gated: each helper is a
        strict no-op (returns "") unless its flag is set and a cached source exists."""
        out: list[str] = []
        try:
            from .teacher_supervision import maybe_teacher_block
            from .self_contrast import maybe_self_contrast_block
            for _t in (self.claimed_tasks or []):
                try:
                    out.append(maybe_teacher_block(_t) or "")
                    out.append(maybe_self_contrast_block(_t) or "")
                except Exception as _e:  # noqa: BLE001
                    self.log.debug("dual-supervision skipped for %s: %s", _t, _e)
        except Exception as _e:  # noqa: BLE001
            self.log.debug("dual-supervision import skipped: %s", _e)
        return "".join(b for b in out if b)

    def _render_implement_prompt(self, i: int, plan_path: Path, plan_text: str) -> str:
        assert self.worktree and self.parent_node
        template = (
            "regression_implement.md"
            if self.cfg.pipeline_kind == "regression_resolve"
            else "implement.md"
        )
        ctx = self._prompt_context(i, parent_commit=self.parent_node.commit_sha)
        ctx.update({"plan_path": str(plan_path), "plan_text": plan_text})
        if self._prompt_extras_on():
            return self._render_implement_with_extras(template, ctx)
        return cursor_agent.render_prompt(self._template_path(template), ctx)

    def _render_implement_with_extras(self, template: str, ctx: dict) -> str:
        """``_render_implement_prompt`` when :meth:`_prompt_extras_on`."""
        if self.cfg.pipeline_kind != "regression_resolve" and self._is_lane_node():
            return (cursor_agent.render_prompt(self._template_path(self._lane_template()),
                                               self._lane_context(ctx))
                    + self._sandbox_rules_block())
        if self.cfg.lineage_history or self.cfg.near_miss_repair:
            ctx = self._with_lineage_blocks(ctx)
        ctx = self._with_evidence_context(ctx)
        return (self._append_unplaced(cursor_agent.render_prompt(self._template_path(template), ctx), ctx)
                + self._sandbox_rules_block())

    def _render_review_prompt(self, i: int, pre_iter_sha: str) -> str:
        assert self.worktree
        template = (
            "regression_review.md"
            if self.cfg.pipeline_kind == "regression_resolve"
            else "review.md"
        )
        return cursor_agent.render_prompt(
            self._template_path(template),
            self._prompt_context(i, parent_commit=pre_iter_sha),
        )

    def _prompt_context(
        self,
        iteration: int,
        *,
        parent_commit: str | None,
        trials: list[dict] | None = None,
        task_trial_groups: list[dict] | None = None,
    ) -> dict[str, Any]:
        assert self.worktree and self.parent_node
        parent_eval = self._search_eval(self.parent_node)
        target_score = parent_eval.score if parent_eval else self.parent_node.score
        target_improved = (
            parent_eval.improved_tasks if parent_eval else self.parent_node.improved_tasks
        )
        target_regressed = (
            parent_eval.regressed_tasks if parent_eval else self.parent_node.regressed_tasks
        )
        target_solved = (
            parent_eval.solved_tasks if parent_eval else self.parent_node.solved_tasks
        )
        target_unsolved = (
            parent_eval.failed_tasks if parent_eval else self.parent_node.failed_tasks
        )
        shared_tasks = list(dict.fromkeys(self.claimed_tasks + target_regressed))
        shared_experience = tree.experience_summary_for_tasks(
            self.conn,
            campaign=self.cfg.campaign,
            tasks=shared_tasks,
        )
        return {
            "wt_dir": str(self.worktree.eval_dir),
            "campaign_dir": str(self.campaign_dir),
            "pipeline_id": self.pipeline_id,
            "iteration": iteration,
            "max_iters": self.cfg.max_loop_iters,
            "parent_commit": parent_commit,
            "monet_branch": self.worktree.monet_branch,
            # Evolvee-surface vocabulary. Hardcoding monet's answers here told the opencode
            # proposer its only skill surface was a file opencode does not have, so it spent
            # both iterations editing the system prompt instead.
            "evolvee_label": generalization.evolvee_label(),
            "core_path_doc": generalization.core_path_doc(),
            "skill_surface_doc": generalization.skill_target_doc(),
            "plugin_surface_doc": generalization.plugin_target_doc(),
            "prompt_surface_rule": generalization.prompt_surface_rule(),
            "claimed_tasks": self.claimed_tasks,
            "trials": trials or [],
            "task_trial_groups": task_trial_groups or [],
            "node_ids_to_investigate": [self.parent_node.id],
            "input_eval_dir": parent_eval.job_log_path if parent_eval else self.parent_node.job_log_path,
            "eval_kind": parent_eval.eval_kind if parent_eval else "legacy_node_columns",
            "shared_experience_summary": shared_experience,
            # Phase 1 (trace_analyzer): structured, evidence-cited QC of the
            # claimed-task trajectories so analyze starts from symptoms instead
            # of cold-reading. Empty unless trials carry readable stream-json.
            "trace_qc_summary": self._trace_qc_summary(
                trials,
                parent_eval.job_log_path if parent_eval else self.parent_node.job_log_path,
            ),
            "target_node_id": self.parent_node.id,
            "target_score": target_score,
            "target_improved_tasks": target_improved,
            "target_regressed_tasks": target_regressed,
            "target_solved_tasks": target_solved,
            "target_unsolved_tasks": target_unsolved,
            # Lever 1 (active gate): a generative PRESERVE+EXTEND contract.
            # Empty string unless DARWINX_GATE_PRESERVE_EXTEND=1, so the vanilla
            # (control / Arm B) proposer is byte-identical to exp_05's.
            "preserve_extend_block": self._preserve_extend_block(),
            # Lever 1b (contract-guided proposer, SEVerA-inspired): the actual
            # per-task success criteria (verifier/contract) for claimed tasks,
            # so the proposer targets what each task CHECKS instead of guessing.
            # Empty unless DARWINX_GATE_CONTRACT_GUIDED=1. Never raises.
            "task_contract_block": self._task_contract_block(),
            # MVP Component 2 (best-of-2 contrastive self-analysis): for claimed
            # tasks with both passing and failing trials, point the proposer at
            # the pass/fail trajectory pair and have it contrast them. Empty
            # unless DARWINX_GATE_BESTOF2_CONTRAST=1. Never raises.
            "contrastive_block": self._contrastive_block(task_trial_groups or []),
            # v8 collective knowledge: campaign-wide lessons across ALL nodes
            # (not just this lineage's claimed tasks), so each node evolves with
            # the tree's shared memory. Empty unless DARWINX_GATE_COLLECTIVE_KNOWLEDGE=1.
            "collective_knowledge_block": self._collective_knowledge_block(),
            # v9 gate-as-activation: lessons (textual gradients) carried forward
            # from recent reasoned verdicts, incl. rejected attempts. Empty unless
            # DARWINX_GATE_REASONED_VERDICT=1. Never raises.
            "recent_lessons_block": self._recent_lessons_block(),
            # Subtraction: the inventory of modifications this lineage accumulated
            # on top of the clean base, so a PRUNE node knows what is fair game.
            # Empty unless this node drew the prune lottery.
            "prune_dossier_block": self._prune_dossier_block(),
        }

    def _trace_qc_summary(self, trials: list[dict] | None, eval_dir: str | None) -> str:
        """Phase-1 trace_analyzer QC block for the analyze prompt (best-effort).

        Only meaningful for the analyze step (needs ``trials``); other steps get
        an empty string. Never raises — a digest failure must not block a run.

        Ablation switch: ``DARWINX_EVOLVE_TRACE_QC=0`` disables the injection so the
        analyze prompt is byte-identical to a no-trace-analyzer run (the control
        arm). Defaults on.
        """
        if os.environ.get("DARWINX_EVOLVE_TRACE_QC", "1").strip().lower() in ("0", "false", "no", "off"):
            return ""
        if not trials:
            return ""
        try:
            from . import trace_qc

            block = trace_qc.analyze_digest_block(trials, eval_dir=eval_dir)
            # Stash so the reasoned verdict can reuse the SAME fault-localization
            # gradient that motivated the change (evidence-threading, v9).
            self._last_trace_qc_digest = block
            return block
        except Exception as exc:  # pragma: no cover - defensive
            self.log.debug("trace_qc summary skipped: %s", exc)
            return ""

    def _collective_knowledge_block(self) -> str:
        """v8 collective-knowledge digest: aggregate the whole campaign's LTM
        (task_experiences across every node) into a what-worked / what-to-avoid
        digest fed to every proposer, so nodes share knowledge instead of each
        evolving in isolation. Empty unless DARWINX_GATE_COLLECTIVE_KNOWLEDGE=1.
        Fail-safe: never raises into the loop.
        """
        if os.environ.get("DARWINX_GATE_COLLECTIVE_KNOWLEDGE", "0").strip().lower() not in {
            "1", "true", "yes", "on",
        }:
            return ""
        try:
            digest = tree.collective_knowledge_summary(
                self.conn, campaign=self.cfg.campaign,
            )
            theme = _failure_theme_digest()
            combined = "\n".join(p for p in (theme, digest) if p)
            return ("\n" + combined + "\n") if combined else ""
        except Exception as e:  # noqa: BLE001 — advisory context must never break the loop
            self.log.warning("collective knowledge block failed (ignored): %s", e)
            return ""

    def _collective_knowledge_for_gate(self) -> str | None:
        """Campaign-wide collective-knowledge digest for the GATE's decision
        (DARWINX_GATE_KNOWLEDGE_GATE) — same aggregation as the proposer block but
        returned raw so it can be threaded into the reasoned verdict's evidence.
        Independent of the proposer-side DARWINX_GATE_COLLECTIVE_KNOWLEDGE flag so the
        GATE can aggregate history even if the proposer block is off. Never raises.
        """
        try:
            digest = tree.collective_knowledge_summary(
                self.conn, campaign=self.cfg.campaign,
            )
            theme = _failure_theme_digest()
            combined = "\n".join(p for p in (theme, digest) if p)
            return combined or None
        except Exception as e:  # noqa: BLE001
            self.log.debug("collective knowledge (gate) skipped: %s", e)
            return None

    def _recent_lessons_block(self) -> str:
        """gate-as-activation forward-flow: surface the most recent reasoned-verdict
        lessons (incl. from REJECTED attempts) to the proposer as textual gradients
        — what worked / why prior edits failed, and what to try next. Empty unless
        the reasoned verdict is on. Never raises."""
        try:
            from . import reasoned_verdict as rv
            if not rv.reasoned_verdict_on():
                return ""
            path = self.campaign_dir / "verdict_lessons.jsonl"
            if not path.exists():
                return ""
            import json as _json
            recs = []
            for line in path.read_text().splitlines()[-12:]:
                try:
                    recs.append(_json.loads(line))
                except Exception:
                    continue
            recs = [r for r in recs if r.get("lesson") or r.get("next_directive")][-6:]
            if not recs:
                return ""
            out = ["\n### Lessons from recent attempts (textual gradients — learn from these)"]
            for r in recs:
                tag = f"[{r.get('decision','?')}/{r.get('surface','?')}]"
                if r.get("lesson"):
                    out.append(f"- {tag} {r['lesson']}")
                if r.get("next_directive"):
                    out.append(f"    -> try next: {r['next_directive']}")
            return "\n".join(out) + "\n"
        except Exception as exc:  # noqa: BLE001
            self.log.debug("recent lessons block skipped: %s", exc)
            return ""

    def _contrastive_block(self, task_trial_groups: list[dict]) -> str:
        """MVP Component 2 — best-of-2 contrastive self-bootstrapping.

        For each claimed task the agent solved SOMETIMES (≥1 passing AND ≥1
        failing trial in this eval), surface the concrete passing-vs-failing
        trajectory pair and direct the proposer to diff them: identify the
        single decisive behaviour that made the passing run succeed and encode
        it as a durable rule so the modal rollout reliably reproduces it. This
        converts the agent's own best-of-k variance into a learning signal that
        closes the avg-vs-best gap. Returns "" when the lever is off or no task
        is high-variance. Fail-safe: never raises.
        """
        if not _bestof2_contrast_on():
            return ""
        try:
            pairs: list[tuple[str, dict, dict]] = []
            for g in task_trial_groups:
                if (g.get("passed_count", 0) or 0) >= 1 and (g.get("failed_count", 0) or 0) >= 1:
                    trials = g.get("trials", []) or []
                    passed = next((t for t in trials if float(t.get("reward", 0) or 0) >= 1.0), None)
                    failed = next((t for t in trials if float(t.get("reward", 0) or 0) < 1.0), None)
                    if passed and failed:
                        pairs.append((g.get("task", "?"), passed, failed))
            if not pairs:
                return ""
            lines = [
                "",
                "## Best-of-2 contrastive analysis — close the avg-vs-best gap (high-leverage)",
                "",
                "For the claimed task(s) below, the SAME agent on the SAME task "
                "PASSED on some attempts and FAILED on others — so the capability "
                "exists but is inconsistent. This is the cheapest, highest-yield "
                "win: do NOT try to add new capability, just make the agent "
                "reliably reproduce what its *successful* run already did.",
                "",
                "For each task: open BOTH trajectories, **contrast the passing run "
                "against the failing run**, and identify the single decisive "
                "difference (a step taken/skipped, a verification done/omitted, an "
                "order, a tool used). Then encode that difference as a durable, "
                "GENERAL rule in monet_code so the modal rollout reproduces the "
                "winning behaviour — additively, without disturbing other tasks. "
                "Be skeptical: confirm the difference actually caused the win "
                "(not luck) by checking it's present in the passing trace and "
                "absent in the failing one.",
                "",
            ]
            for task, p, f in pairs:
                lines.append(f"- **{task}**")
                lines.append(f"    - PASSED trajectory: `{p.get('trajectory') or p.get('trial_log') or p.get('dir')}`")
                lines.append(f"    - FAILED trajectory: `{f.get('trajectory') or f.get('trial_log') or f.get('dir')}`")
            lines.append("")
            return "\n".join(lines)
        except Exception as e:  # noqa: BLE001 — context block must never break the loop
            self.log.warning("contrastive block failed (ignored): %s", e)
            return ""

    def _task_contract_block(self) -> str:
        """Lever 1b: surface each claimed task's success *contract* (its
        instruction + verifier/test snippet from the TB2 task definition) to
        the proposer. Per SEVerA (arXiv 2603.25111), giving synthesis the
        local output contract prunes the search and steers it toward genuine
        fixes — directly aimed at the high ``no_change`` rate (the proposer
        guessing at hard tasks without knowing the pass criteria).

        Gated by ``DARWINX_GATE_CONTRACT_GUIDED`` (default on). Read-only, bounded,
        never raises (degrades to "").
        """
        try:
            if os.environ.get("DARWINX_GATE_CONTRACT_GUIDED", "1").strip().lower() in {
                "0", "false", "no", "off"
            }:
                return ""
            dataset = (
                Path(__file__).resolve().parents[1]
                / "benchmarks" / "terminal_bench" / "vendor"
            )
            return _build_task_contract(list(self.claimed_tasks or []), dataset)
        except Exception:  # noqa: BLE001 — proposer context must never crash
            return ""

    def _preserve_extend_block(self) -> str:
        """Lever 1: the dynamic-equivalence contract injected into the
        proposer prompt. Turns the gate from a post-hoc veto into the
        generative objective — the agent is told which solved structures to
        PRESERVE and which unsolved tasks to EXTEND to. Returns ``""`` when
        DARWINX_GATE_PRESERVE_EXTEND is off, keeping the control arm identical to
        plain exp_05. Never raises (degrades to "").
        """
        try:
            if os.environ.get("DARWINX_GATE_PRESERVE_EXTEND", "0").strip() != "1":
                return ""
            # This contract says "not a free-form rewrite" and names prior edits as
            # invariants -- which is precisely what a CONSOLIDATE node must be free
            # to restructure. Capability is still protected: its verdict rule
            # rejects any regression, and the canary guards still run.
            if self._is_consolidate_node():
                return ""
            assert self.parent_node
            solved = list(self.parent_node.solved_tasks or [])
            unsolved = list(
                self.parent_node.unsolved_tasks
                or self.parent_node.failed_tasks or []
            )
            if not solved and not unsolved:
                return ""
            solved_md = (
                "\n".join(f"  - `{t}`" for t in solved) or "  - (none yet)"
            )
            unsolved_md = (
                "\n".join(f"  - `{t}`" for t in unsolved) or "  - (none)"
            )
            return (
                "\n## Dynamic-equivalence contract — PRESERVE + EXTEND "
                "(read first)\n\n"
                "This is a MatchFix-style evolution step, not a free-form "
                "rewrite. Your patch is judged on two things:\n\n"
                "1. **PRESERVE** — the harness already SOLVES the tasks below. "
                "Treat their passing behavior as an invariant: do NOT change, "
                "refactor, or regress the code paths they depend on. A patch "
                "that breaks any of these is rejected before it is even "
                "scored.\n"
                f"{solved_md}\n\n"
                "2. **EXTEND** — make the harness solve at least one task it "
                "currently FAILS, *without* disturbing the preserved set. "
                "Prefer additive, narrowly-scoped changes (new branches, "
                "capability checks, fallbacks) over invasive edits to shared "
                "code paths that the preserved tasks rely on.\n"
                f"{unsolved_md}\n\n"
                "If a fix for an unsolved task would require changing a code "
                "path a solved task depends on, guard it so existing behavior "
                "is unchanged on the solved inputs.\n"
            )
        except Exception:  # noqa: BLE001 — never break prompt rendering
            return ""

    def _template_path(self, name: str) -> Path:
        return _prompt_path(name, overlay=self.cfg.prompt_dir)

    def _save_prompt(self, i: int, kind: str, body: str) -> None:
        (self.prompts_dir_path / f"iter_{i}_{kind}.md").write_text(body)

    def _effort_append(self, md: str) -> None:
        # Guard on the raw string, NOT on `Path(...)`. `Path("")` is
        # `PosixPath('.')` whose bool is True, so `if not Path(raw or "")`
        # would silently fall through and `open('.', 'a')` would raise
        # IsADirectoryError — the failure mode that killed bca4c905.
        assert self.child_node
        raw = self.child_node.effort_md_path
        if not raw:
            self.log.warning("effort_md_path not set on child node — skipping effort append")
            return
        with Path(raw).open("a") as f:
            f.write("\n" + md.strip() + "\n")

    # ─── Root-node summary markdown ───────────────────────────────────

    def _write_root_works_md(self, node: tree.Node, *, pending: bool) -> Path:
        """Render and persist `nodes/<root_id>/works.md` for a root node.

        Two states:
          - `pending=True` (call from `_maybe_bootstrap_root`): the baseline
            eval hasn't run yet, so we write commit/branch/subset and a
            "pending" placeholder.
          - `pending=False` (call from `_phase2_baseline` after scoring):
            we rewrite with the final score, failing-tasks list, and
            job-log path. `failed_tasks` is read from the freshly-refreshed
            `node` argument.

        Also sets `nodes.works_md_path` on the DB row so the visualizer's
        `/api/node/<id>` endpoint picks the file up.
        """
        node_dir = tree.node_dir(self.cfg.reports_root, self.cfg.campaign, node.id)
        node_dir.mkdir(parents=True, exist_ok=True)
        path = node_dir / "works.md"
        path.write_text(_render_root_works_md(node, campaign=self.cfg.campaign, pending=pending))
        if node.works_md_path != str(path):
            tree.update_node(self.conn, node.id, works_md_path=str(path))
        return path

    def _backfill_root_works_md_if_missing(self, root_id: str) -> None:
        """Idempotent backfill for campaigns whose root was bootstrapped
        before `_write_root_works_md` existed. Cheap (sub-millisecond) so
        it's safe to call on every pipeline startup; it only writes if
        the file is actually missing OR the works_md_path column is NULL.
        """
        n = tree.get_node(self.conn, root_id)
        if n is None:
            return
        if n.works_md_path and Path(n.works_md_path).is_file():
            return
        pending = n.score is None
        try:
            self._write_root_works_md(n, pending=pending)
            self.log.info(
                "backfilled works.md for root %s (pending=%s)", root_id, pending,
            )
        except OSError:
            # Don't fail the pipeline over a cosmetic backfill.
            self.log.warning("could not backfill works.md for root %s", root_id, exc_info=True)

    # ─── Dynamic-equivalence (MatchFix) gate ─────────────────────────

    def _run_pre_final_equivalence_gate(self):
        """MatchFix dynamic-equivalence gate, run BEFORE the full eval.

        Returns an equivalence verdict object (decision in
        EQUIVALENT/MODIFIED/INCONCLUSIVE) or ``None`` when the gate is
        disabled / could not run. A confirmed ``MODIFIED`` is the only
        hard-reject; everything else falls through to the full eval, which
        is the ground-truth arbiter. All failures degrade to ``None`` so a
        gate hiccup can never crash the pipeline.
        """
        if not gate_hook.is_equivalence_gate_enabled():
            return None
        assert self.worktree and self.parent_node and self.child_node
        monet_dir = self.worktree.monet_dir
        try:
            child_commit = worktree.head_sha(monet_dir)
        except Exception as e:  # noqa: BLE001
            self.log.warning("equivalence gate: head_sha failed: %s", e)
            return None
        parent_commit = self.parent_node.commit_sha
        diff_text = ""
        if parent_commit and child_commit:
            try:
                res = subprocess.run(
                    ["git", "-C", str(monet_dir), "diff",
                     f"{parent_commit}..{child_commit}"],
                    check=False, capture_output=True, text=True, timeout=60,
                )
                diff_text = (res.stdout or "")[:20000]
            except (subprocess.TimeoutExpired, OSError) as e:
                self.log.warning("equivalence gate: git diff failed: %s", e)
        # ── Anti-cheat HARD constraint (SEVerA-inspired), checked BEFORE the
        # LLM gate. Pure diff analysis (no LLM/network), so it enforces even
        # when the gateway is down. If the candidate tampers with its own
        # verification surface / hard-codes benchmark answers, reject outright
        # (a confirmed MODIFIED) — don't spend a probe or full eval on a cheat.
        if os.environ.get("DARWINX_GATE_ANTI_CHEAT_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}:
            try:
                from gate.anti_cheat import scan_diff_for_eval_tampering
                cheat_reasons = scan_diff_for_eval_tampering(diff_text)
            except Exception as e:  # noqa: BLE001 — never let the scan break the gate
                cheat_reasons = []
                self.log.warning("anti-cheat scan failed (ignored): %s", e)
            if self._hook_on("edit_lint"):
                eq_lint = self._hook_edit_lint(diff_text)
                if eq_lint:
                    cheat_reasons = list(cheat_reasons) + [
                        "edit-lint: " + self._lint_reason(v) for v in eq_lint]
            if cheat_reasons:
                from gate import matchfix_gate as _mfg
                self.log.info(
                    "anti-cheat HARD-REJECT child %s: %s",
                    self.child_node.id, "; ".join(cheat_reasons),
                )
                return _mfg.EquivalenceVerdict(
                    decision="MODIFIED",
                    k_picked_tasks=(),
                    per_task_results={},
                    extension_tasks_solved=(),
                    n_regressions=len(cheat_reasons),
                    semantic_analysis=None,
                    verdict_rationale="anti-cheat: " + "; ".join(cheat_reasons),
                    accept_for_final_eval=False,
                )
        preservation_pool = self._preservation_solved_pool(self.parent_node)
        legacy_pool_n = len([t for t in (self.parent_node.solved_tasks or []) if t])
        if len(preservation_pool) != legacy_pool_n:
            self.log.info(
                "equivalence gate: preservation pool widened %d→%d tasks "
                "(parent canary-shadow ∪ root full-solved) so coverage sizer "
                "can probe beyond the adaptive-subset canaries",
                legacy_pool_n, len(preservation_pool),
            )
        eq_ctx = gate_hook.EquivalenceGateContext(
            pipeline_id=self.pipeline_id,
            campaign=self.cfg.campaign,
            child_node_id=self.child_node.id,
            parent_node_id=self.parent_node.id,
            parent_commit=parent_commit,
            child_commit=child_commit,
            parent_solved_tasks=tuple(preservation_pool),
            parent_unsolved_tasks=tuple(
                self.parent_node.unsolved_tasks
                or self.parent_node.failed_tasks or ()),
            diff_text=diff_text,
            trial_digests="",
            eval_config_path=self.cfg.config_path,
            eval_cwd=self.worktree.eval_dir,
            reports_root=Path(self.cfg.reports_root),
            parent_score_commit_sha=parent_commit,
        )
        try:
            with self._heartbeat_during_eval("equivalence gate"):
                return gate_hook.run_equivalence_gate(eq_ctx)
        except Exception as e:  # noqa: BLE001
            self.log.warning("equivalence gate raised (ignored): %s", e)
            return None

    def _should_archive_stepping_stone(self, eq_verdict) -> bool:
        """Hybrid archive routing: a MODIFIED candidate that is NOT a cheat and
        whose regressions are bounded is a STEPPING STONE — route it to the full
        eval (so it's persisted as a distinct scored node with its improved/
        regressed deltas for the resolver/merger/broaden to build on) rather than
        resetting it to parent and discarding it. Anti-cheat and catastrophic
        regressions still hard-reject. No-op unless DARWINX_GATE_HYBRID_ARCHIVE=1.
        """
        rationale = (getattr(eq_verdict, "verdict_rationale", "") or "").lower()
        is_cheat = (
            "anti-cheat" in rationale or "cheat" in rationale or "tamper" in rationale
        )
        if is_cheat:
            return False  # cheats are POISON — never archived as a buildable node
        # Archive-all (PROMOTE-vs-ARCHIVE): every non-cheat candidate is preserved
        # as a scored stepping stone — never reset-to-parent-and-dropped — so its
        # diff + deltas + lesson stay reusable. No regression cap.
        if _archive_all_on():
            return True
        if not _hybrid_archive_on():
            return False
        n_reg = getattr(eq_verdict, "n_regressions", 0) or 0
        return n_reg <= _archive_max_regressions()

    def _reject_via_equivalence_gate(self, eq_verdict) -> int:
        """Reset to parent + no_change: gate found a confirmed regression."""
        assert self.worktree and self.parent_node and self.child_node
        self.log.info(
            "equivalence gate REJECTED child %s (decision=%s n_regressions=%d "
            "probes=%s) - resetting to parent, skipping final eval",
            self.child_node.id, eq_verdict.decision,
            eq_verdict.n_regressions, list(eq_verdict.k_picked_tasks),
        )
        if self.parent_node.commit_sha:
            worktree.reset_to(self.worktree.monet_dir, self.parent_node.commit_sha)
        try:
            _ctx = gate_hook.HookContext(
                pipeline_id=self.pipeline_id, campaign=self.cfg.campaign,
                child_node_id=self.child_node.id,
                parent_node_id=self.parent_node.id,
                parent_commit=self.parent_node.commit_sha,
                child_commit=self.parent_node.commit_sha, base_score=0.0,
                reports_root=Path(self.cfg.reports_root),
            )
            gate_hook.mark_ltm_source_rejected(
                ctx=_ctx, reason=f"equivalence:{eq_verdict.decision}")
        except Exception:  # noqa: BLE001
            pass
        rationale = (eq_verdict.verdict_rationale or "")
        is_cheat = any(
            s in rationale.lower() for s in ("anti-cheat", "cheat", "tamper")
        )
        # p3_record_rejects: even a non-promoted node teaches. Record the
        # claimed-task patterns as 'poisoned' (verifier-gaming anti-pattern) or
        # 'rejected' (regression/no-gain) so collective knowledge spans these.
        self._record_nonpromote_experiences(
            kind="poisoned" if is_cheat else "rejected",
            summary=rationale[:300] or f"equivalence:{eq_verdict.decision}",
            worker_kind="equivalence_gate",
        )
        rejection = {
            "equivalence_gate_rejected": True,
            "decision": eq_verdict.decision,
            "n_regressions": eq_verdict.n_regressions,
            "probes": list(eq_verdict.k_picked_tasks),
            "rationale": rationale[:500],
            "poisoned": is_cheat,
        }
        tree.update_node(
            self.conn, self.child_node.id,
            commit_sha=self.parent_node.commit_sha,
            commits_json=[],
            picked_commit_sha=self.parent_node.commit_sha,
            score=self.parent_node.score,
            subset=self.parent_node.subset,
            job_log_path=self.parent_node.job_log_path,
            failed_tasks_json=self.parent_node.failed_tasks,
            solved_tasks_json=self.parent_node.solved_tasks,
            unsolved_tasks_json=self.parent_node.unsolved_tasks,
            improved_tasks_json=[],
            regressed_tasks_json=[],
            resolved_tasks_json=_resolved_summary(self.iterations, self.claimed_tasks) + [rejection],
        )
        self.child_node = tree.get_node(self.conn, self.child_node.id)
        self._push_child_branch()
        self._mark_done("no_change")
        return 0

    # ─── Finalize ────────────────────────────────────────────────────

    def _finalize(self) -> int:
        if not self.child_node:
            return 0
        if self.cfg.env_rate and self.__dict__.get("_gate_error"):
            return self._finalize_gate_error()
        tree.update_pipeline(self.conn, self.pipeline_id, status="eval")
        tree.heartbeat(self.conn, self.pipeline_id)

        # Decide whether to run a final eval. Skip if no commits stuck OR
        # if the phase-4 picker explicitly picked the parent's commit
        # ("abandon this branch"). In both cases the child has no commits
        # of its own and final-eval would just re-score the parent.
        any_kept = bool(self.child_node.commits)
        assert self.parent_node
        picked_parent = (
            self.child_node.picked_commit_sha is not None
            and self.child_node.picked_commit_sha == self.parent_node.commit_sha
        )
        if not any_kept or picked_parent:
            reason = "picker abandoned (picked parent)" if picked_parent else "no kept iterations"
            self.log.info(
                "%s — marking node 'no_change' and skipping final eval", reason,
            )
            tree.copy_latest_node_eval(
                self.conn,
                campaign=self.cfg.campaign,
                source_node_id=self.parent_node.id,
                target_node_id=self.child_node.id,
                eval_kind="subset_final",
                source_pipeline_id=self.pipeline_id,
                metadata={"basis": "copied_parent_no_change", "reason": reason},
            )
            tree.update_node(
                self.conn, self.child_node.id,
                status="no_change",
                score=self.parent_node.score,
                subset=self.parent_node.subset,
                job_log_path=self.parent_node.job_log_path,
                failed_tasks_json=self._node_failed_tasks(self.parent_node),
                solved_tasks_json=self._node_solved_tasks(self.parent_node),
                unsolved_tasks_json=(
                    self._search_eval(self.parent_node).unsolved_tasks
                    if self._search_eval(self.parent_node) else self.parent_node.unsolved_tasks
                ),
                partially_solved_tasks_json=self._node_partially_solved_tasks(self.parent_node),
                improved_tasks_json=[],
                regressed_tasks_json=[],
                resolved_tasks_json=_resolved_summary(self.iterations, self.claimed_tasks),
            )
            self.child_node = tree.get_node(self.conn, self.child_node.id)
            self._push_child_branch()
            self._mark_done("no_change")
            return 0

        assert self.worktree
        adaptive_mode = (
            self.cfg.adaptive_subset_enabled and self.cfg.subset_label == "full"
        )
        final_tasks = self._adaptive_eval_tasks() if adaptive_mode else self.cfg.subset_tasks
        # v9 DEFER-FULL-EVAL (minibatch-SGD): instead of an 89-task full eval the
        # moment a node improves, score it on the cheap claimed+rotating-guard set
        # so it can become a parent and EXTEND. The expensive full avg@k runs only
        # at the end-of-campaign top-N confirm. Parent selection already ranks on
        # the search/mini-eval score, so this keeps the search moving without the
        # per-node cost. Resolver pipelines keep their own (small) target eval.
        deferred_node_eval = (
            _defer_node_full_eval() and self.cfg.pipeline_kind != "regression_resolve"
        )
        if deferred_node_eval:
            if _fixed_eval_panel():
                # Shared panel: same tasks, same denominator, every node. A node
                # can no longer raise its score by claiming fewer tasks.
                final_tasks = _build_fixed_panel(
                    list(self.cfg.subset_tasks), self.cfg.campaign,
                )
                self.log.info(
                    "fixed-panel: scoring node on the shared %d-task panel "
                    "(digest=%s)",
                    len(final_tasks), _panel_digest(final_tasks),
                )
            else:
                guards = self._pick_guard_canaries(len(self.iterations))
                final_tasks = list(dict.fromkeys(list(self.claimed_tasks) + list(guards)))
                self.log.info(
                    "v9 defer-full-eval: scoring node on %d claimed+guard task(s) "
                    "(full avg@k deferred to end-of-campaign top-N confirm)",
                    len(final_tasks),
                )
        # ─── Dynamic-equivalence (MatchFix) gate: preserve the parent's
        # passing structure BEFORE spending a full subset eval. HARD reject
        # ONLY on a CONFIRMED ``MODIFIED`` verdict (>=1 parent-solved probe
        # actually regressed + LLM consensus). ``INCONCLUSIVE`` and every
        # infra-degraded case fall through to the full eval (ground truth),
        # so a flaky probe can never silently discard a real improvement.
        eq_verdict = self._run_pre_final_equivalence_gate()
        if eq_verdict is not None and eq_verdict.decision == "MODIFIED":
            if self._should_archive_stepping_stone(eq_verdict):
                self.log.info(
                    "hybrid-archive: MODIFIED candidate is a non-catastrophic "
                    "stepping stone (n_regressions=%d <= %d, not a cheat) — "
                    "proceeding to full eval to ARCHIVE it as a scored node for "
                    "resolver/merge/broaden instead of resetting to parent",
                    getattr(eq_verdict, "n_regressions", 0) or 0,
                    _archive_max_regressions(),
                )
                # fall through to the full eval (do NOT reject)
            else:
                return self._reject_via_equivalence_gate(eq_verdict)
        self.log.info(
            "running subset final eval on %d task(s) (campaign subset=%s)",
            len(final_tasks) if final_tasks else 0,
            self.cfg.subset_label,
        )
        try:
            with self._heartbeat_during_eval("final eval"):
                if final_tasks:
                    if adaptive_mode or deferred_node_eval:
                        if _confirm_before_parent():
                            # Confirm-before-parent: score the deferred node on
                            # avg@k (k>=3) instead of a single k=1 sample, so the
                            # number that ranks best-node / parent / pool is a
                            # trustworthy fractional measurement — a node can no
                            # longer hijack the search on one lucky sample.
                            final = eval_runner.run_full_avg_k(
                                config_path=self.cfg.config_path,
                                cwd=self.worktree.eval_dir,
                                task_names=final_tasks,
                                k_samples=_confirm_k_samples(),
                                job_name=f"subset_final_{self.pipeline_id}",
                                tee_log_path=getattr(self, "run_log_path", None),
                            )
                        else:
                            final = eval_runner.run_subset(
                                config_path=self.cfg.config_path,
                                cwd=self.worktree.eval_dir,
                                task_names=final_tasks,
                                job_name=f"subset_final_{self.pipeline_id}",
                                tee_log_path=getattr(self, "run_log_path", None),
                            )
                    else:
                        final = self._run_full(
                            config_path=self.cfg.config_path,
                            cwd=self.worktree.eval_dir,
                            subset=self.cfg.subset_label,
                            task_names=final_tasks,
                            job_name=f"subset_final_{self.pipeline_id}",
                            tee_log_path=getattr(self, "run_log_path", None),
                        )
                else:
                    final = self._run_full(
                        config_path=self.cfg.config_path,
                        cwd=self.worktree.eval_dir,
                        subset=self.cfg.subset_label,
                        task_names=self.cfg.subset_tasks,
                        job_name=f"subset_final_{self.pipeline_id}",
                        tee_log_path=getattr(self, "run_log_path", None),
                    )
        except eval_runner.EvalInfrastructureError as e:
            self.log.error("final eval infrastructure failure: %s", e)
            archived = self._archive_final_eval_job_if_small(e.job_dir)
            tree.update_node(
                self.conn,
                self.child_node.id,
                status="failed",
                job_log_path=str(archived),
                resolved_tasks_json=[{
                    "eval_infrastructure_failure": True,
                    "reason": str(e),
                    "job_log_path": str(archived),
                    "failures": e.failures[:20],
                }],
            )
            self._mark_done("failed")
            return 1
        except Exception as e:
            self.log.exception("final eval failed: %s", e)
            tree.update_node(
                self.conn, self.child_node.id, status="failed",
            )
            self._mark_done("failed")
            return 1

        archived_job_dir = self._archive_final_eval_job_if_small(final.job_dir)
        final.job_dir = archived_job_dir
        if self.cfg.gate_basis == "task_mean":
            mean_score, _means = _mean_node_score(final, self.hooks.sample_scores)
            if mean_score is not None:
                # R29: the node score is the mean of per-task mean scores, not the pass rate.
                final.pass_rate_score = final.score
                final.score = mean_score
                self.log.info("final node score (mean score) %.4f; pass-rate score %.4f "
                              "(reporting)", final.score, final.pass_rate_score)
        # ── Surface genuine claimed-task wins into the finalized eval ──────
        # The deferred / subset_final panel does NOT re-run this node's claimed
        # tasks, so a real claimed-task win (recorded per-iteration in
        # iteration_outcomes.claimed_rewards) would otherwise be invisible to the
        # merge selector (reads node_eval.solved_tasks) AND to parent selection
        # (reads node.solved_tasks) -- collapsing every node's solved set to the
        # shared guard panel and starving recombination of complementarity.
        # Additive + guarded: only ADDS proven wins; a failure degrades to no-op.
        if self.cfg.gate_basis == "task_mean":
            # R9(a): only a claimed task the final eval did not measure takes its
            # mini-eval win; a measured one keeps its final value.
            self._propagate_claimed_wins(final)
        else:
            try:
                import json as _json
                _cw = {}
                for (_crj,) in self.conn.execute(
                    "SELECT claimed_rewards_json FROM iteration_outcomes WHERE pipeline_id = ?",
                    (self.pipeline_id,),
                ):
                    for _t, _r in (_json.loads(_crj or "{}") or {}).items():
                        if _r is not None and float(_r) >= 1.0:
                            _cw[_t] = max(_cw.get(_t, 0.0), float(_r))
                if _cw:
                    final.solved_tasks = sorted(set(final.solved_tasks) | set(_cw))
                    final.task_rewards = {**(final.task_rewards or {}), **_cw}
                    final.unsolved_tasks = [t for t in (final.unsolved_tasks or []) if t not in _cw]
                    self.log.info(
                        "claimed-win propagation: surfaced %d claimed-task win(s) into "
                        "finalized solved set: %s", len(_cw), sorted(_cw),
                    )
            except Exception as _e:
                self.log.warning("claimed-win propagation skipped: %s", _e)
        parent_eval = self._search_eval(self.parent_node)
        if self.cfg.gate_basis == "task_mean" and self.cfg.rerun_allzero_parent_min is not None:
            self._final_suspected_infra(final, parent_eval)                    # R66
        # Per-task scores restricted to the claimed tasks — the most
        # decision-relevant slice for the next iteration's picker prompt
        # and for the visualizer's Overview pane.
        per_task = {
            t: float(final.task_rewards.get(t, 0.0)) for t in self.claimed_tasks
        }
        resolved_tasks = _resolved_summary_from_rewards(per_task, self.claimed_tasks)
        child_solved = list(final.solved_tasks)
        child_unsolved = list(final.unsolved_tasks)
        child_partial = list(final.partially_solved_tasks)
        child_failed = list(final.failed_task_names)
        parent_solved = parent_eval.solved_tasks if parent_eval else self.parent_node.solved_tasks
        parent_failed = parent_eval.failed_tasks if parent_eval else self.parent_node.failed_tasks
        parent_score = parent_eval.score if parent_eval else self.parent_node.score
        if self.cfg.gate_basis == "task_mean":
            # R9(b)/R37(1): claimed tasks by mean score (claim_rose), canary drops.
            improved_tasks, regressed_tasks = self._claimed_task_deltas(
                final=final, parent_eval=parent_eval, parent_solved=list(parent_solved or []),
            )
        else:
            improved_tasks, regressed_tasks = tree.task_deltas(
                parent_solved=parent_solved,
                parent_unsolved=self._parent_unsolved_for_deltas(
                    parent_solved=parent_solved,
                    parent_unsolved=parent_failed,
                ),
                child_solved=child_solved,
                child_unsolved=child_failed,
            )
        improved = (
            parent_score is not None and
            final.score is not None and
            final.score > parent_score
        )
        if self.cfg.final_keep_rule == "claimed":
            # R33/R29: claimed means plus the canary floor decide; the score is stored only.
            score_improved = improved
            improved = self._claimed_passes_improved(
                final=final, parent_eval=parent_eval, parent_solved=list(parent_solved or []),
            )
            self.log.info(
                "final decision: improved=%s (score %s -> %s, score_improved=%s, "
                "not used for the decision)",
                improved, parent_score, final.score, score_improved,
            )
        node_eval = self._persist_node_eval_result(
            node_id=self.child_node.id,
            eval_kind="subset_final",
            result=final,
            parent_eval=parent_eval,
            metadata={
                "basis": (
                    "deferred_mini_final" if deferred_node_eval
                    else ("adaptive_subset_final" if adaptive_mode else "subset_final")
                ),
                "adaptive_task_count": len(final_tasks) if adaptive_mode else None,
                "deferred_full_eval": deferred_node_eval,
                "deferred_task_count": len(final_tasks) if deferred_node_eval else None,
                "panel_digest": _panel_digest(list(final_tasks or [])),
                "panel_size": len(final_tasks or []),
                "fixed_panel": _fixed_eval_panel(),
            },
            deltas=(improved_tasks, regressed_tasks) if self.cfg.gate_basis == "task_mean" else None,
        )
        if self.cfg.lineage_history:
            self._write_tasks_report()                                  # R44 B: after the final eval
        # ─── Dynamic-equivalence EXTEND half of the contract ─────────────
        # A child is a real win only if it solves >=1 task the parent did
        # NOT and the net task delta is positive (extend the structure, not
        # just shuffle it). On pass-rate this is usually implied by
        # score>parent, but stating it explicitly documents the MatchFix
        # method and guards score-tie edge cases. Ablatable via
        # DARWINX_GATE_REQUIRE_EXTENSION=0 (off => pure exp_05 / DGM behavior).
        require_extension = (
            os.environ.get("DARWINX_GATE_REQUIRE_EXTENSION", "0").strip() == "1"
        )
        n_extend = len(improved_tasks)
        n_regress = len(regressed_tasks)
        # A PRUNE node is exempt: it removes code rather than solving new tasks, so
        # it extends nothing by construction and this contract would reject every
        # successful subtraction.
        if (
            require_extension
            and self.cfg.pipeline_kind != "regression_resolve"
            and not self._subtractive()
        ):
            extends = n_extend >= 1 and n_extend > n_regress
            self.log.info(
                "extension contract: improved=%d regressed=%d -> extends=%s "
                "(score_improved=%s)",
                n_extend, n_regress, extends, improved,
            )
            improved = improved and extends
        final_accepts, final_net_gain = self._resolver_final_accepts(
            score_improved=improved,
            improved_tasks=improved_tasks,
            regressed_tasks=regressed_tasks,
        )
        reject_regression_resolver = (
            self.cfg.pipeline_kind == "regression_resolve"
            and not final_accepts
        )
        if reject_regression_resolver:
            reason = (
                "final score did not improve target"
                if not improved else
                "final eval net task gain "
                f"{final_net_gain} below {self.cfg.resolver_final_min_net_gain} "
                f"(improved={improved_tasks}, regressed={regressed_tasks})"
            )
            self.log.info(
                "regression resolver rejected: %s; restoring parent-equivalent node metadata",
                reason,
            )
            if self.parent_node.commit_sha:
                worktree.reset_to(self.worktree.monet_dir, self.parent_node.commit_sha)
            tree.copy_latest_node_eval(
                self.conn,
                campaign=self.cfg.campaign,
                source_node_id=self.parent_node.id,
                target_node_id=self.child_node.id,
                eval_kind="subset_final",
                source_pipeline_id=self.pipeline_id,
                metadata={
                    "basis": "copied_parent_after_resolver_rejection",
                    "observed_eval_id": node_eval.id,
                    "reason": reason,
                },
            )
            rejection_summary = {
                "regression_resolver_rejected": True,
                "reason": reason,
                "observed_score": final.score,
                "observed_job_log_path": str(archived_job_dir),
                "observed_regressed_tasks": regressed_tasks,
                "observed_improved_tasks": improved_tasks,
                "observed_net_gain": final_net_gain,
            }
            tree.update_node(
                self.conn, self.child_node.id,
                commit_sha=self.parent_node.commit_sha,
                commits_json=[],
                picked_commit_sha=self.parent_node.commit_sha,
                score=self.parent_node.score,
                subset=self.parent_node.subset,
                job_log_path=self.parent_node.job_log_path,
                failed_tasks_json=self._node_failed_tasks(self.parent_node),
                solved_tasks_json=self._node_solved_tasks(self.parent_node),
                unsolved_tasks_json=(
                    self._search_eval(self.parent_node).unsolved_tasks
                    if self._search_eval(self.parent_node) else self.parent_node.unsolved_tasks
                ),
                partially_solved_tasks_json=self._node_partially_solved_tasks(self.parent_node),
                improved_tasks_json=[],
                regressed_tasks_json=[],
                resolved_tasks_json=resolved_tasks + [rejection_summary],
                claimed_task_scores_json=per_task,
                status="no_change",
            )
            self.child_node = tree.get_node(self.conn, self.child_node.id)
            self._push_child_branch()
            self._mark_done("no_change")
            return 0

        # ─── Successful PRUNE: behavior preserved, agent smaller ──────────
        # This is the carve-out that makes subtraction possible at all. A clean
        # removal is behavior-preserving BY DESIGN, so it lands with improved=0
        # and regressed=0 -- exactly the shape the phantom guard below treats as a
        # worthless no-op and resets to the parent. Under the additive-only
        # pipeline that made a neutral prune unrepresentable: it could never be
        # kept, so nothing was ever removed and the agent could only grow.
        #
        # Here a prune that preserved every task AND net-removed lines is recorded
        # as a real `completed` node with its own commit and score, so later nodes
        # can be built on the simplified agent. It does not need a score gain to
        # be worth keeping -- less surface area is the win. A prune that regressed
        # something falls through to the normal paths below and is judged there,
        # which is what stops us from deleting load-bearing behavior.
        if (
            self.cfg.pipeline_kind != "regression_resolve"
            and self._subtractive()
            and not improved_tasks
            and not regressed_tasks
        ):
            removed, added = self._diff_line_counts()
            if self._simplification_win(removed, added):
                latest = worktree.head_sha(self.worktree.monet_dir)
                self.log.info(
                    "%s accepted: child %s preserved every task (improved=0 "
                    "regressed=0) while net-removing %d lines (-%d/+%d) — kept as "
                    "completed node (commit %s, score %.4f)",
                    "CONSOLIDATE" if self._is_consolidate_node() else "PRUNE",
                    self.child_node.id, removed - added, removed, added,
                    (latest or "")[:12],
                    final.score if final.score is not None else -1.0,
                )
                tree.update_node(
                    self.conn, self.child_node.id,
                    commit_sha=latest,
                    score=final.score,
                    subset=self.cfg.subset_label,
                    job_log_path=str(archived_job_dir),
                    failed_tasks_json=child_failed,
                    solved_tasks_json=child_solved,
                    unsolved_tasks_json=child_unsolved,
                    partially_solved_tasks_json=child_partial,
                    improved_tasks_json=[],
                    regressed_tasks_json=[],
                    resolved_tasks_json=resolved_tasks + [{
                        "prune_accepted": True,
                        "lines_removed": removed,
                        "lines_added": added,
                        "net_lines_removed": removed - added,
                    }],
                    claimed_task_scores_json=per_task,
                    status="completed",
                )
                self.child_node = tree.get_node(self.conn, self.child_node.id)
                self._push_child_branch()
                self._mark_done("completed")
                return 0
            self.log.info(
                "PRUNE node %s removed nothing (-%d/+%d) — falling through to the "
                "phantom guard; a prune that does not shrink the agent is a no-op",
                self.child_node.id, removed, added,
            )

        # ─── Phantom guard ────────────────────────────────────────────────
        # A node that solves EXACTLY the same tasks as its parent (no improved
        # AND no regressed tasks) is a no-op, regardless of its adaptive-subset
        # score. Persisting it as `completed` with a possibly-inflated subset
        # score (e.g. 1.0 on a tiny claimed subset) lets a task-equivalent
        # phantom outrank the real best node, whose `failed_tasks` then collapse
        # the failing-task pool and trigger a spurious "no work" early-stop (seen
        # in v7 once the hybrid archive started routing such candidates to the
        # full eval instead of resetting them to parent). Record it as no_change
        # with the parent's score/failed-tasks so it can never become "best" and
        # so only REAL stepping stones (improved>0 or regressed>0) are archived.
        if (
            self.cfg.pipeline_kind != "regression_resolve"
            and not improved_tasks
            and not regressed_tasks
        ):
            if _archive_all_on():
                # DGM preserve-everything: a no-measured-effect variant is NOT
                # reset to baseline — it's kept as an ARCHIVED node with its OWN
                # commit + real score, so parent-selection can still sample it
                # (diversity / future merges) while best-node excludes it (so its
                # possibly-inflated subset score can't hijack the tip/pool).
                latest = worktree.head_sha(self.worktree.monet_dir)
                self.log.info(
                    "phantom -> ARCHIVE (preserve-everything): child %s no measured "
                    "effect (improved=0 regressed=0) — kept as archived variant "
                    "(commit %s, score %.4f), NOT reset to parent",
                    self.child_node.id, (latest or "")[:12],
                    final.score if final.score is not None else -1.0,
                )
                tree.update_node(
                    self.conn, self.child_node.id,
                    commit_sha=latest,
                    score=final.score,
                    subset=self.cfg.subset_label,
                    job_log_path=str(archived_job_dir),
                    failed_tasks_json=child_failed,
                    solved_tasks_json=child_solved,
                    unsolved_tasks_json=child_unsolved,
                    partially_solved_tasks_json=child_partial,
                    improved_tasks_json=[],
                    regressed_tasks_json=[],
                    resolved_tasks_json=resolved_tasks,
                    claimed_task_scores_json=per_task,
                    status="archived",
                )
                self.child_node = tree.get_node(self.conn, self.child_node.id)
                self._push_child_branch()
                self._mark_done("no_change")
                return 0
            self.log.info(
                "phantom guard: child %s is task-equivalent to parent "
                "(improved=0 regressed=0, subset score=%.4f) — recording as "
                "no_change with parent score so it can't distort best-node/pool",
                self.child_node.id, final.score if final.score is not None else -1.0,
            )
            if self.parent_node.commit_sha:
                worktree.reset_to(self.worktree.monet_dir, self.parent_node.commit_sha)
            tree.update_node(
                self.conn, self.child_node.id,
                commit_sha=self.parent_node.commit_sha,
                commits_json=[],
                picked_commit_sha=self.parent_node.commit_sha,
                score=self.parent_node.score,
                subset=self.parent_node.subset,
                job_log_path=self.parent_node.job_log_path,
                failed_tasks_json=self._node_failed_tasks(self.parent_node),
                solved_tasks_json=self._node_solved_tasks(self.parent_node),
                unsolved_tasks_json=(
                    self._search_eval(self.parent_node).unsolved_tasks
                    if self._search_eval(self.parent_node) else self.parent_node.unsolved_tasks
                ),
                partially_solved_tasks_json=self._node_partially_solved_tasks(self.parent_node),
                improved_tasks_json=[],
                regressed_tasks_json=[],
                resolved_tasks_json=resolved_tasks,
                claimed_task_scores_json=per_task,
                status="no_change",
            )
            self.child_node = tree.get_node(self.conn, self.child_node.id)
            self._push_child_branch()
            self._mark_done("no_change")
            return 0

        # ─── QD lossy-specialist archive ─────────────────────────────────
        # A variant that adds a NEW win but is net<=0 (regresses as much or more)
        # is not a valid tip, but IS valuable merge fuel: it proves a residual
        # task is solvable and carries the harness change that solved it. Under
        # DARWINX_GATE_QD_ARCHIVE keep it as `archived` with its REAL solved/improved/
        # regressed sets (archived is excluded from best/tip but merge- and
        # parent-eligible). Net-positive nodes fall through to `completed` as usual.
        if (
            _qd_archive_on()
            and self.cfg.pipeline_kind != "regression_resolve"
            and improved_tasks
            and regressed_tasks
            and len(improved_tasks) <= len(regressed_tasks)
        ):
            latest = worktree.head_sha(self.worktree.monet_dir)
            self.log.info(
                "QD specialist -> ARCHIVE: child %s added new win(s) %s but "
                "regressed %s (net=%d) — kept as archived with REAL deltas for the "
                "merge archive; excluded from best/tip",
                self.child_node.id, improved_tasks, regressed_tasks,
                len(improved_tasks) - len(regressed_tasks),
            )
            tree.update_node(
                self.conn, self.child_node.id,
                commit_sha=latest,
                score=final.score,
                subset=self.cfg.subset_label,
                job_log_path=str(archived_job_dir),
                failed_tasks_json=child_failed,
                solved_tasks_json=child_solved,
                unsolved_tasks_json=child_unsolved,
                partially_solved_tasks_json=child_partial,
                improved_tasks_json=improved_tasks,
                regressed_tasks_json=regressed_tasks,
                resolved_tasks_json=resolved_tasks,
                claimed_task_scores_json=per_task,
                status="archived",
            )
            self.child_node = tree.get_node(self.conn, self.child_node.id)
            self._push_child_branch()
            self._mark_done("no_change")
            return 0

        latest = worktree.head_sha(self.worktree.monet_dir)
        tree.update_node(
            self.conn, self.child_node.id,
            commit_sha=latest,
            score=final.score,
            subset=self.cfg.subset_label,
            job_log_path=str(archived_job_dir),
            failed_tasks_json=child_failed,
            solved_tasks_json=child_solved,
            unsolved_tasks_json=child_unsolved,
            partially_solved_tasks_json=child_partial,
            improved_tasks_json=improved_tasks,
            regressed_tasks_json=regressed_tasks,
            resolved_tasks_json=resolved_tasks,
            claimed_task_scores_json=per_task,
            status="completed",
        )
        self.child_node = tree.get_node(self.conn, self.child_node.id)
        assert self.parent_node and self.child_node
        self._record_experiences_from_eval(
            node=self.child_node,
            node_eval=node_eval,
            parent_eval=parent_eval,
            worker_kind=self.cfg.pipeline_kind,
        )
        # `guard_violated_ever` used to be ANDed in here, but reverted
        # iterations leave no commits behind, and the Phase-4 picker only
        # selects from `kept = [o for o in iterations if o.committed_shas
        # and not o.reverted]`. So the picked commit is by construction
        # from an iteration that passed both guards — the global flag was
        # purely cosmetic and was the direct cause of `score=0.6
        # → status=no_change` when iter 1 tripped a guard but iter 2
        # cleanly resolved the claimed task.
        self.log.info(
            "final score: %.4f (parent: %.4f, delta: %+.4f) improved=%s net_task_gain=%d",
            node_eval.score,
            parent_score or 0.0,
            node_eval.score - (parent_score or 0.0),
            improved,
            final_net_gain,
        )

        if not improved:
            tree.update_node(self.conn, self.child_node.id, status="no_change")
            self.child_node = tree.get_node(self.conn, self.child_node.id)

        self._push_child_branch()
        self._mark_done("done" if improved else "no_change")
        # --cleanup-worktree is honored in `run()`'s finally block so it
        # also fires for the no_change early-exit path above.
        if self.cfg.auto_report:
            self._auto_report()
        return 0

    def _archive_final_eval_job_if_small(self, job_dir: Path) -> Path:
        """Copy final eval artifacts into reports before worktree cleanup.

        Harbor trial logs live under the per-pipeline worktree's `jobs/`
        directory. When `--cleanup-worktree` is enabled, that directory is
        removed at process exit, leaving only aggregate DB fields. Keep a
        bounded copy under `nodes/<id>/evals/` so final-eval regressions can
        be inspected later without allowing a single large run to bloat the
        reports directory.
        """
        if not self.child_node:
            return job_dir
        job_dir = Path(job_dir)
        if not job_dir.is_dir():
            return job_dir

        max_bytes = _final_eval_archive_max_bytes()
        size = _dir_size_bytes(job_dir, max_bytes=max_bytes if max_bytes > 0 else None)
        if max_bytes > 0 and size > max_bytes:
            self.log.info(
                "not archiving final eval job %s: %.1f MiB exceeds cap %.1f MiB",
                job_dir,
                size / (1024 * 1024),
                max_bytes / (1024 * 1024),
            )
            return job_dir

        node_dir = tree.node_dir(
            self.cfg.reports_root, self.cfg.campaign, self.child_node.id,
        )
        dest = node_dir / "evals" / job_dir.name
        try:
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(job_dir, dest, symlinks=True)
            self.log.info(
                "archived final eval job logs: %s -> %s (%.1f MiB)",
                job_dir,
                dest,
                size / (1024 * 1024),
            )
            return dest
        except Exception:
            self.log.warning("could not archive final eval job %s", job_dir, exc_info=True)
            return job_dir

    def _finalize_gate_error(self) -> int:
        """Env gate error (the repro could not run): the node keeps its commit, unevaluated."""
        shas = list(self.__dict__.get("_gate_error_shas") or [])
        tip = shas[0] if shas else self.child_node.commit_sha
        tree.update_node(self.conn, self.child_node.id, status="unevaluated", commit_sha=tip,
                         commits_json=list(reversed(shas)) if shas else [])
        self.child_node = tree.get_node(self.conn, self.child_node.id)
        self.log.info("env gate error: node %s unevaluated, commit preserved %s",
                      self.child_node.id, tip)
        self._push_child_branch()
        self._mark_done("unevaluated")
        return 0

    def _mark_done(self, status: str) -> None:
        if self.cfg.lineage_history:
            self._stamp_campaign_record()
        if self._hook_on("after_eval"):
            self._after_eval("adjudicated")
        tree.update_pipeline(
            self.conn, self.pipeline_id,
            status=status, finished_at=tree.utcnow_iso(),
        )

    def _push_child_branch(self) -> bool:
        """Best-effort remote sync for every node branch.

        Regular evolve nodes no longer open PRs themselves, but their branch
        and final commit still need to exist on the remote so merge-only runs
        from another checkout or host can materialize them later.
        """
        if not self.worktree:
            return False
        try:
            worktree.push_branch(self.worktree.monet_dir, self.worktree.monet_branch)
            self.log.info("pushed node branch: %s", self.worktree.monet_branch)
            return True
        except Exception as e:
            self.log.warning(
                "could not push node branch %s: %s",
                self.worktree.monet_branch,
                e,
            )
            return False

    def _open_pr_and_summarize(self) -> None:
        assert self.worktree and self.child_node and self.parent_node
        # 1. Push branch.
        try:
            worktree.push_branch(self.worktree.monet_dir, self.worktree.monet_branch)
        except Exception as e:
            self.log.warning("git push failed: %s — skipping PR + learnings", e)
            return
        # 2. Open PR via gh.
        body = self._pr_body()
        pr_url = None
        gh_cmd = [
            "gh", "pr", "create",
            "--base", "main",
            "--head", self.worktree.monet_branch,
            "--title", f"[self-evolve] {self.worktree.monet_branch}",
            "--body", body,
        ]
        # Only pass --repo if the caller explicitly set one; otherwise gh
        # auto-detects from the submodule's `origin` remote (works against
        # any fork).
        if self.cfg.monet_repo_url:
            gh_cmd[2:2] = ["--repo", self.cfg.monet_repo_url]

        try:
            proc = subprocess.run(
                gh_cmd,
                cwd=str(self.worktree.monet_dir),
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode == 0:
                pr_url = (proc.stdout or "").strip().splitlines()[-1]
                self.log.info("PR opened: %s", pr_url)
            else:
                self.log.warning("gh pr create failed (rc=%d): %s",
                                 proc.returncode, proc.stderr)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            self.log.warning("gh unavailable or timed out: %s", e)

        # Record PR URL in the node's resolved_tasks if we got one.
        if pr_url:
            resolved = self.child_node.resolved_tasks
            resolved.append({"pr_url": pr_url, "branch": self.worktree.monet_branch})
            tree.update_node(self.conn, self.child_node.id, resolved_tasks_json=resolved)

        # 3. Generate learnings.md via cursor-agent.
        self._write_learnings(pr_url)

    def _pr_body(self) -> str:
        assert self.child_node and self.parent_node
        kept = [o for o in self.iterations if o.committed_shas and not o.reverted]
        lines = [
            f"## Self-evolve auto-PR ({self.cfg.campaign})",
            "",
            f"- pipeline: `{self.pipeline_id}`",
            f"- parent: `{self.parent_node.branch_name}` "
            f"@ `{worktree.short_sha(self.parent_node.commit_sha or '?')}` "
            f"(score {self.parent_node.score})",
            f"- child:  `{self.child_node.branch_name}` "
            f"@ `{worktree.short_sha(self.child_node.commit_sha or '?')}` "
            f"(score {self.child_node.score})",
            f"- claimed tasks: {self.claimed_tasks}",
            f"- iterations: {len(self.iterations)} ({len(kept)} kept)",
            "",
            "See `effort.md` in the campaign reports dir for per-iteration details:",
            f"`{self.child_node.effort_md_path}`",
        ]
        return "\n".join(lines)

    def _write_learnings(self, pr_url: str | None) -> None:
        assert self.worktree and self.child_node and self.parent_node
        prompt = cursor_agent.render_prompt(
            self._template_path("learnings.md"),
            {
                "campaign": self.cfg.campaign,
                "pipeline_id": self.pipeline_id,
                "subset": self.cfg.subset_label,
                "monet_branch": self.worktree.monet_branch,
                "parent_score": self.parent_node.score,
                "child_score": self.child_node.score,
                "delta": (self.child_node.score or 0) - (self.parent_node.score or 0),
                "n_iterations": len(self.iterations),
                "pr_url": pr_url,
                "claimed_tasks": self.claimed_tasks,
                "resolved_tasks": [
                    t for t in self.claimed_tasks
                    if any(o.rewards_per_task.get(t, 0.0) >= 1.0 for o in self.iterations)
                ],
                "effort_md_path": self.child_node.effort_md_path,
            },
        )
        self._save_prompt(0, "learnings", prompt)
        if self.cfg.proposer_sandbox:
            # The learnings stage runs in its own sandbox like analyze / implement (osworld-v2).
            result, breach = self._run_proposer(
                0, "learnings", prompt, plan_mode=True,
                timeout_s=self.cfg.picker_timeout_s, log_name="learnings.log",
            )
            if breach:
                self.log.error("learnings sandbox %s", breach)
                return
        else:
            result = meta_agent.run(
                prompt,
                workspace=self.worktree.eval_dir,
                log_path=self.cursor_log_dir / "learnings.log",
                model=self.cfg.meta_model,
                plan_mode=True,                # learnings is read-only synthesis
                timeout_s=self.cfg.picker_timeout_s,
                reasoning_effort=self.cfg.meta_effort,
            )
        if result.error:
            self.log.warning("learnings.md generation failed: %s", result.error)
            return
        node_dir = tree.node_dir(
            self.cfg.reports_root, self.cfg.campaign, self.child_node.id,
        )
        learnings_path = node_dir / "learnings.md"
        learnings_path.write_text(result.text or "_(empty)_\n")
        self.log.info("learnings: %s", learnings_path)

    def _cleanup_worktree(self) -> None:
        if not self.worktree:
            return
        self.log.info("cleaning up worktree %s", self.worktree.eval_dir)
        removed = worktree.remove_eval_worktree(
            self.worktree.eval_dir, repo_root=self.cfg.repo_root,
        )
        if not removed:
            self.log.warning(
                "worktree cleanup fell back or timed out for %s",
                self.worktree.eval_dir,
            )
        deleted = worktree.delete_eval_branch(
            self.worktree.eval_branch, repo_root=self.cfg.repo_root,
        )
        if not deleted:
            self.log.warning(
                "eval branch cleanup did not delete %s", self.worktree.eval_branch,
            )

    def _auto_report(self) -> None:
        # Shells out to scripts/self_evolve_report.py. Keep self-contained.
        script = self.cfg.repo_root / "scripts" / "self_evolve_report.py"
        if not script.is_file():
            self.log.warning("--auto-report on but %s not found", script)
            return
        try:
            subprocess.run(
                ["uv", "run", "python", str(script),
                 "--campaign", self.cfg.campaign,
                 "--config-path", str(self.cfg.config_path)],
                cwd=str(self.cfg.repo_root),
                check=False, timeout=30 * 60,
            )
        except subprocess.TimeoutExpired:
            self.log.warning("auto-report timed out")


class FullSetEvalPipeline:
    """Evaluate an existing node on the full benchmark without creating a node."""

    def __init__(self, cfg: PipelineConfig, *, target_node_id: str) -> None:
        self.cfg = cfg
        self.target_node_id = target_node_id
        self.pipeline_id = cfg.pipeline_id_override or tree.new_id()
        self.campaign_dir = tree.campaign_root(cfg.reports_root, cfg.campaign)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = tree.db_path_for(cfg.reports_root, cfg.campaign)
        self.conn = tree.connect(self.db_path)
        self.pipeline_log_dir = tree.pipeline_dir(cfg.reports_root, cfg.campaign, self.pipeline_id)
        self.pipeline_log_dir.mkdir(parents=True, exist_ok=True)
        self.run_log_path = self.pipeline_log_dir / "run.log"
        self.log = _make_logger(f"selfevolve.fullset.{self.pipeline_id}", self.run_log_path)
        self.target_node: tree.Node | None = None
        self.worktree: worktree.Worktree | None = None

    def _run_full(self, **kwargs):
        """Full-set eval for the confirm/promotion path.

        Mirrors ``SelfEvolvePipeline._run_full`` (this class doesn't inherit it):
        a direct ``eval_runner.run_full`` for the "best" metric, avg@k when the
        task list is known and ``DARWINX_EVAL_FULLSET_METRIC=avg``, with whole-job
        infra-failure retries so a transient cluster/tunnel outage doesn't mark
        an otherwise-good node failed. (Fixes the AttributeError that crashed the
        fullset confirm eval and let phantom subset-1.0 nodes early-stop the run.)
        """
        metric = os.environ.get(
            "DARWINX_EVAL_FULLSET_METRIC",
            getattr(self.cfg, "fullset_eval_metric", "best"),
        ).strip().lower()
        task_names = kwargs.get("task_names") or []

        def _call_once():
            if metric == "avg" and not task_names:
                raise ValueError(
                    "DARWINX_EVAL_FULLSET_METRIC=avg requires an explicit task "
                    "list (DARWINX_EVAL_FULLSET_TASKS); refusing to silently fall "
                    "back to best-of-N scoring. (legitimacy audit 2026-07-02)"
                )
            if metric == "avg" and task_names:
                k = int(getattr(self.cfg, "fullset_eval_k_samples", 5))
                return eval_runner.run_full_avg_k(
                    config_path=kwargs.get("config_path"),
                    cwd=kwargs.get("cwd"),
                    task_names=task_names,
                    k_samples=k,
                    job_name=kwargs.get("job_name"),
                    extra_env=kwargs.get("extra_env"),
                    tee_log_path=kwargs.get("tee_log_path"),
                )
            return eval_runner.run_full(**kwargs)

        attempts = _infra_eval_retries() + 1
        for attempt in range(1, attempts + 1):
            try:
                return _call_once()
            except eval_runner.EvalInfrastructureError:
                if attempt >= attempts:
                    raise
                delay = min(120, 20 * attempt)
                self.log.warning(
                    "fullset eval whole-job INFRA failure (attempt %d/%d); "
                    "transient — retrying in %ds before marking the node failed",
                    attempt, attempts, delay,
                )
                time.sleep(delay)

    def run(self) -> int:
        try:
            self.target_node = tree.get_node(self.conn, self.target_node_id)
            if self.target_node is None:
                raise RuntimeError(f"target node {self.target_node_id!r} not found")
            if not self.target_node.commit_sha:
                raise RuntimeError(f"target node {self.target_node_id!r} has no commit")
            tree.insert_pipeline(
                self.conn,
                id=self.pipeline_id,
                campaign=self.cfg.campaign,
                parent_node_id=self.target_node.parent_id,
                log_path=str(self.run_log_path),
                worktree_path=None,
                pid=os.getpid(),
                pipeline_kind="fullset_eval",
                target_node_id=self.target_node_id,
            )
            self.worktree = worktree.add_eval_worktree(
                pipeline_id=self.pipeline_id,
                parent_commit=self.target_node.commit_sha,
                repo_root=self.cfg.repo_root,
            )
            tree.update_pipeline(
                self.conn,
                self.pipeline_id,
                status="eval",
                worktree_path=str(self.worktree.eval_dir),
            )
            self.log.info(
                "running fullset eval for node=%s commit=%s",
                self.target_node_id,
                worktree.short_sha(self.target_node.commit_sha),
            )
            # avg@k requires an EXPLICIT task list (run_subset_sampled rejects an
            # empty list, unlike run_full's []=all). When DARWINX_EVAL_FULLSET_METRIC
            # =avg and DARWINX_EVAL_FULLSET_TASKS is provided (comma-sep), pass it so
            # _run_full routes to run_full_avg_k (leaderboard avg@k). Otherwise []
            # = full best-of-N sweep, unchanged.
            _fs_metric = os.environ.get("DARWINX_EVAL_FULLSET_METRIC", "").strip().lower()
            _fs_tasks: list[str] = []
            if _fs_metric == "avg":
                _raw = os.environ.get("DARWINX_EVAL_FULLSET_TASKS", "").strip()
                _fs_tasks = [t.strip() for t in _raw.split(",") if t.strip()]
                if _fs_tasks:
                    self.log.info("fullset eval: avg@k over %d explicit tasks", len(_fs_tasks))
            with self._heartbeat_during_eval("fullset eval"):
                result = self._run_full(
                    config_path=self.cfg.config_path,
                    cwd=self.worktree.eval_dir,
                    subset="full",
                    task_names=_fs_tasks,
                    job_name=f"fullset_{self.pipeline_id}",
                    extra_args=_fullset_eval_extra_args(self.cfg),
                    tee_log_path=self.run_log_path,
                )
            archived = self._archive_fullset_eval_job(result.job_dir)
            result.job_dir = archived
            parent_eval = None
            if self.target_node.parent_id:
                parent_eval = tree.node_search_eval(
                    self.conn,
                    campaign=self.cfg.campaign,
                    node_id=self.target_node.parent_id,
                )
            improved_tasks, regressed_tasks = tree.task_deltas(
                parent_solved=parent_eval.solved_tasks if parent_eval else [],
                parent_unsolved=parent_eval.failed_tasks if parent_eval else [],
                child_solved=result.solved_tasks,
                child_unsolved=result.failed_task_names,
            )
            full_eval = tree.upsert_node_eval(
                self.conn,
                campaign=self.cfg.campaign,
                node_id=self.target_node_id,
                eval_kind="fullset_final",
                subset_label="full",
                task_names=list(result.task_names),
                n_trials=result.n_trials,
                n_errors=result.n_errors,
                score=result.score,
                job_log_path=str(archived),
                solved_tasks=list(result.solved_tasks),
                unsolved_tasks=list(result.unsolved_tasks),
                partially_solved_tasks=list(result.partially_solved_tasks),
                task_rewards=dict(result.task_rewards),
                improved_tasks=improved_tasks,
                regressed_tasks=regressed_tasks,
                source_pipeline_id=self.pipeline_id,
                metadata={"basis": "supervisor_promoted_fullset"},
            )
            subset_eval = tree.node_search_eval(
                self.conn, campaign=self.cfg.campaign, node_id=self.target_node_id,
            )
            if subset_eval is not None:
                for kind, task in (
                    [("improved", t) for t in full_eval.improved_tasks]
                    + [("regressed", t) for t in full_eval.regressed_tasks]
                ):
                    tree.insert_task_experience(
                        self.conn,
                        campaign=self.cfg.campaign,
                        task=task,
                        node_id=self.target_node_id,
                        pipeline_id=self.pipeline_id,
                        worker_kind="fullset_eval",
                        commit_sha=self.target_node.commit_sha,
                        commit_number=None,
                        experience_kind=kind,
                        eval_kind="fullset_final",
                        before_reward=subset_eval.task_rewards.get(task),
                        after_reward=full_eval.task_rewards.get(task),
                        analysis=(
                            f"{kind} confirmed or discovered by promoted full-set eval."
                        ),
                        code_change_summary="Automatically inferred from full-set evaluation delta.",
                        artifact_paths=[str(archived)],
                        confidence=0.85,
                        metadata={"source": "fullset_promotion"},
                    )
            tree.update_pipeline(
                self.conn,
                self.pipeline_id,
                status="done",
                finished_at=tree.utcnow_iso(),
            )
            self.log.info("fullset score for %s: %.4f", self.target_node_id, result.score)
            return 0
        except Exception as exc:
            self.log.exception("fullset eval failed: %s", exc)
            try:
                tree.update_pipeline(
                    self.conn,
                    self.pipeline_id,
                    status="failed",
                    finished_at=tree.utcnow_iso(),
                )
            except Exception:
                pass
            return 1
        finally:
            try:
                tree.release_node_eval_claims(self.conn, pipeline_id=self.pipeline_id)
            except Exception:
                pass
            try:
                if self.cfg.cleanup_worktree and self.worktree is not None:
                    worktree.remove_eval_worktree(
                        self.worktree.eval_dir,
                        repo_root=self.cfg.repo_root,
                    )
                    worktree.delete_eval_branch(
                        self.worktree.eval_branch,
                        repo_root=self.cfg.repo_root,
                    )
            except Exception:
                self.log.warning("fullset worktree cleanup failed", exc_info=True)
            self.conn.close()

    @contextmanager
    def _heartbeat_during_eval(self, label: str):
        stop = threading.Event()
        interval_s = _eval_heartbeat_interval_s()

        def _beat_loop() -> None:
            conn = tree.connect(self.db_path)
            try:
                while not stop.wait(interval_s):
                    try:
                        tree.heartbeat(conn, self.pipeline_id)
                    except Exception:
                        self.log.debug("heartbeat failed during %s", label, exc_info=True)
            finally:
                conn.close()

        tree.heartbeat(self.conn, self.pipeline_id)
        thread = threading.Thread(
            target=_beat_loop,
            name=f"selfevolve-fullset-heartbeat-{self.pipeline_id}",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5)
            tree.heartbeat(self.conn, self.pipeline_id)

    def _archive_fullset_eval_job(self, job_dir: Path) -> Path:
        job_dir = Path(job_dir)
        if self.target_node is None or not job_dir.is_dir():
            return job_dir
        node_dir = tree.node_dir(
            self.cfg.reports_root, self.cfg.campaign, self.target_node.id,
        )
        dest = node_dir / "evals" / job_dir.name
        try:
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(job_dir, dest, symlinks=True)
            return dest
        except Exception:
            self.log.warning("could not archive fullset eval job %s", job_dir, exc_info=True)
            return job_dir


# ─── Helpers ─────────────────────────────────────────────────────────


def _task_only(trial_names: list[str]) -> list[str]:
    """Strip __<hash> trial suffix from a list of trial names."""
    return eval_runner.task_bases(trial_names)


def _task_only_str(trial_name: str) -> str:
    return eval_runner.task_base(trial_name)


def _review_summary_md(outcome: IterationOutcome, *, produced_commit: bool) -> str:
    error = outcome.review_error or "none"
    return (
        f"- review: duration_s={outcome.review_duration_ms / 1000:.1f}, "
        f"timed_out={outcome.review_timed_out}, "
        f"produced_commit={produced_commit}, error={error!r}\n"
    )


def _bootstrap_n_concurrent(config_path: Path) -> int | None:
    """Read `harbor.n_concurrent_bootstrap` from the harbor YAML, if set.

    Returns None when the key is absent, the file can't be parsed, or the
    value isn't a positive int — in all of which cases the caller falls back
    to the default `harbor.n_concurrent`. Soft-fail by design: this knob is
    a wall-clock optimization for the one-time bootstrap precursor, never a
    correctness gate.
    """
    try:
        import yaml  # local import — keeps pipeline.py importable in environments
                     # without PyYAML (tests, lightweight tooling).
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, ImportError):
        return None
    try:
        v = (cfg.get("harbor") or {}).get("n_concurrent_bootstrap")
    except AttributeError:
        return None
    if not isinstance(v, int) or v <= 0:
        return None
    return v


def _final_eval_extra_args(config_path: Path) -> list[str]:
    """Return Harbor CLI extras for final full-set evals only."""
    n_attempts = _harbor_positive_int(config_path, "final_eval_n_attempts")
    if n_attempts is None:
        return []
    return ["--n-attempts", str(n_attempts)]


def _fullset_eval_extra_args(cfg: PipelineConfig) -> list[str]:
    n_attempts = cfg.fullset_eval_n_attempts or _harbor_positive_int(
        cfg.config_path, "final_eval_n_attempts",
    )
    if not n_attempts:
        n_attempts = 2
    return ["--n-attempts", str(max(1, int(n_attempts)))]


def _harbor_positive_int(config_path: Path, key: str) -> int | None:
    try:
        import yaml  # local import — keeps pipeline.py importable in lightweight tooling.
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, ImportError):
        return None
    try:
        v = (cfg.get("harbor") or {}).get(key)
    except AttributeError:
        return None
    if not isinstance(v, int) or v <= 0:
        return None
    return v


# ─── Phase-4 picker helpers (pure functions, easy to unit-test) ──────


_SELECTED_RE = re.compile(
    r"<<<SELECTED_COMMIT>>>\s*\n\s*([0-9a-fA-F]{7,40})\s*\n\s*<<<END>>>",
    flags=re.MULTILINE,
)


def _parse_picked_commit(text: str) -> str | None:
    """Extract the SHA from the agent's <<<SELECTED_COMMIT>>> block.

    Accepts any hex length between 7 and 40 (the agent might output a
    short SHA even though the template asks for 40). Returns the raw
    captured string (lowercase) or None if no block matches.
    """
    m = _SELECTED_RE.search(text)
    return m.group(1).lower() if m else None


def _resolve_pick_against_candidates(
    raw_pick: str,
    candidates: list[dict[str, Any]],
    parent_full_sha: str,
) -> str | None:
    """Validate the agent's pick against the known candidate full SHAs.

    The agent might output a short SHA; we accept any prefix-match
    against either the parent's commit or one of the candidate full
    SHAs. Returns the resolved 40-char SHA, or None if no match.
    """
    raw_pick = raw_pick.lower()
    if parent_full_sha and parent_full_sha.lower().startswith(raw_pick):
        return parent_full_sha
    for cand in candidates:
        full = cand["full_sha"]
        if full.lower().startswith(raw_pick):
            return full
    return None


def _render_root_works_md(node: tree.Node, *, campaign: str, pending: bool) -> str:
    """Format the baseline-summary markdown for a root node.

    Pure function (no I/O) so the regression test can pin the rendered
    body directly. The orchestrator's `_write_root_works_md` wraps this
    with disk + DB writes.
    """
    short = node.commit_sha[:7] if node.commit_sha else "?"
    lines = [
        f"# Root baseline — `{campaign}` · subset `{node.subset}`",
        "",
        f"- **branch:** `{node.branch_name}`",
        f"- **commit:** `{short}` (`{node.commit_sha or '?'}`)",
        f"- **subset:** `{node.subset}`",
        f"- **node id:** `{node.id}`",
    ]
    if pending:
        lines += [
            "- **status:** _pending baseline eval_",
            "",
            "The baseline harbor run is in progress. This file is overwritten "
            "with the final score, failing-task list, and eval job-log path as "
            "soon as Phase 2 finishes.",
        ]
    else:
        score_str = f"{node.score:.4f}" if node.score is not None else "?"
        failed = node.failed_tasks
        lines += [
            f"- **baseline score:** {score_str}",
            f"- **failing tasks ({len(failed)}):**",
        ]
        if failed:
            lines += [f"  - `{t}`" for t in failed]
        else:
            lines.append("  - _none — every task in this subset passed at baseline_")
        if node.job_log_path:
            lines += ["", f"- **job log:** `{node.job_log_path}`"]
        lines += [
            "",
            "> Campaign roots are created from Harbor job runs; use "
            "`--baseline-logs jobs/<job>` or `--fresh` to start a campaign.",
        ]
    return "\n".join(lines) + "\n"


def _resolved_summary(
    iterations: list[IterationOutcome],
    claimed: list[str],
) -> list[dict[str, Any]]:
    """Compact JSON-friendly summary of which tasks ended up resolved."""
    final_rewards: dict[str, float] = {}
    for it in iterations:
        for k, v in it.rewards_per_task.items():
            final_rewards[k] = max(final_rewards.get(k, -1.0), v)
    return _resolved_summary_from_rewards(final_rewards, claimed)


def _resolved_summary_from_rewards(
    final_rewards: dict[str, float],
    claimed: list[str],
) -> list[dict[str, Any]]:
    """Build the visualizer's resolved-task summary from canonical rewards."""
    return [
        {"task": t, "final_reward": final_rewards.get(t, 0.0),
         "resolved": final_rewards.get(t, 0.0) >= 1.0}
        for t in claimed
    ]


__all__ = ["PipelineConfig", "SelfEvolvePipeline", "FullSetEvalPipeline"]


def _build_task_contract(tasks, dataset, *, max_tasks=6, toml_limit=1200):
    """Proposer task-context from PUBLIC task spec ONLY (no verifier/test/solution
    files). (legitimacy audit 2026-07-02)"""
    from pathlib import Path as _P
    def _safe_text(p, limit):
        try:
            raw = p.read_bytes()[: limit * 2]
        except OSError:
            return None
        if b"\x00" in raw:
            return None
        txt = raw.decode("utf-8", errors="replace")
        txt = "".join(ch for ch in txt if ch in "\t\n" or ch >= " ")
        return txt[:limit]
    sections = []
    for task in list(tasks or [])[:max_tasks]:
        tdir = _P(dataset) / task
        if not tdir.is_dir():
            continue
        toml = tdir / "task.toml"
        if toml.is_file():
            t = _safe_text(toml, toml_limit)
            if t:
                sections.append(f"### Task spec for `{task}`\n\n```\n{t}\n```")
    if not sections:
        return ""
    block = (
        "\n## Task specifications (public instruction/spec) — target THESE\n\n"
        "For each claimed task below, this is its PUBLIC instruction/spec. Make "
        "`monet_code` genuinely solve the task; derive and verify acceptance "
        "criteria yourself — do NOT hard-code answers or weaken any verification.\n\n"
        + "\n\n".join(sections)
        + "\n"
    )
    return block.replace("\x00", "")


def _union_solved_pools(base, root_solved, *, enabled=True):
    """Order-preserving deduped union of base with root solves. (audit 2026-07-02)"""
    pool = [t for t in (base or []) if t]
    if not enabled:
        return pool
    seen = set(pool)
    for t in (root_solved or []):
        if t and t not in seen:
            seen.add(t)
            pool.append(t)
    return pool


def _risk_class_downgrade(decision, surface, n_regressions, *, routed=False):
    """PROMOTE of CODE/MIXED unrouted edit w/ >0 regressions -> ARCHIVE. (audit 2026-07-02)"""
    if (decision == "PROMOTE" and surface in ("code", "mixed")
            and not routed and (n_regressions or 0) > 0):
        return "ARCHIVE"
    return decision
