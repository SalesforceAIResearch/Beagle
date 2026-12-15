"""The per-task mean-score rules of ``gate_basis: task_mean`` (R29 and its amendments).

mean score: the mean of a task's k sample scores. Under ``task_mean`` this is the metric: the
mini-eval gate, the canary floor, the node score and the final ``improved`` flag compare mean
scores. pass rate: the fraction of samples with score > 0.99, kept for reporting only
(``mean 0.62 (3/5)``). For a binary grader the two are the same number, and every rule below
reduces to the pass-rate rule it replaced.

This module holds arithmetic only. Where the samples come from is the benchmark's business: the
pipeline reads them through ``EvolveHooks.sample_scores(job_dir) -> {task: [score, ...]}``.
"""
from __future__ import annotations

from collections.abc import Callable

PASS_ABOVE = 0.99


def format_rate(value) -> str:
    """Three decimals, or n/a when this side has no measurement."""
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def pass_and_partial(scores: list[float]) -> tuple[float, float]:
    """Return (pass_rate, mean_partial). A pass is score > 0.99."""
    if not scores:
        raise ValueError("pass_and_partial requires at least one score")
    values = [float(score) for score in scores]
    passed = sum(1 for score in values if score > PASS_ABOVE)
    return passed / len(values), sum(values) / len(values)


def units_from_scores(scores: dict[str, list[float]]) -> tuple[dict[str, float], dict[str, float]]:
    """(pass rate by task, mean partial by task) from ``task -> sample scores``."""
    rates: dict[str, float] = {}
    means: dict[str, float] = {}
    for task, values in (scores or {}).items():
        if values:
            rates[task], means[task] = pass_and_partial(list(values))
    return rates, means


# --- R29: the rules, on per-task mean score -------------------------------------------

#: A claimed task may not fall below the parent mean by more than this (noise tolerance).
CLAIM_NOISE_TOL = 0.05
#: At least one claimed task must rise by this much over the parent mean.
CLAIM_MIN_GAIN = 0.10
#: Final ``improved``: the claimed means' sum must rise by this much in total.
IMPROVED_MIN_SUM_GAIN = 0.10
#: Held-out keep: the held-out means' sum must rise by more than this ...
HELDOUT_MIN_SUM_GAIN = 0.10
#: ... and no held-out task may drop by this much or more.
HELDOUT_MAX_TASK_DROP = 0.30
_EPS = 1e-9


def format_mean(scores) -> str:
    """``mean 0.62 (3/5)``: the metric, then the pass count kept for reporting."""
    if not scores:
        return "mean n/a"
    rate, mean = pass_and_partial(list(scores))
    n = len(scores)
    return f"mean {mean:.2f} ({round(rate * n)}/{n})"


# --- R42: per-task tolerance from the parent's own samples (gate_tolerance: parent_sd) -----

GATE_TOLERANCE_MODES = ("fixed", "parent_sd")
#: Claimed task: tol = min(TOL_MAX, max(TOL_MIN, sd_parent)). Canaries are not touched by
#: R42: their floor stays the fixed regression margin in both modes.
TOL_MIN, TOL_MAX = 0.05, 0.15


def sd_population(scores) -> float:
    """Population standard deviation (divide by n) of the parent's k sample scores."""
    values = [float(v) for v in scores or []]
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def claim_tolerance(parent_scores, mode: str = "fixed") -> float:
    """The "down" tolerance of one claimed task. fixed: 0.05. parent_sd: the parent's sd
    clamped to [0.05, 0.15]; a parent with no samples gets the fixed 0.05."""
    if mode != "parent_sd" or not parent_scores:
        return CLAIM_NOISE_TOL
    return min(TOL_MAX, max(TOL_MIN, sd_population(parent_scores)))


def claimed_verdict(child: dict[str, float], parent: dict[str, float],
                    tol: dict[str, float] | None = None) -> tuple[str, list[str]]:
    """Mini-eval rule over the claimed tasks' mean scores: (verdict, tasks behind it).

    ``down`` when some task's child mean is below parent mean - tol(task) (0.05 unless
    ``tol`` gives a per-task value, R42); else ``keep`` when some task's child mean rose per
    :func:`claim_rose` (at least min(parent + 0.10, 0.99) and above the parent); else
    ``no_change``. ``child`` and ``parent`` hold the same tasks.
    """
    tol = tol or {}
    down = [t for t in child if child[t] < parent[t] - tol.get(t, CLAIM_NOISE_TOL) - _EPS]
    if down:
        return "down", down
    up = [t for t in child if claim_rose(child[t], parent[t])]
    return ("keep", up) if up else ("no_change", [])


#: R29 amendment: near the ceiling the "+0.10" clause is met at this child mean.
CLAIM_CEILING = 0.99


def claim_rose(child: float, parent: float) -> bool:
    """The "at least one claimed task up" clause for one task (R29 amendment).

    child mean >= min(parent mean + 0.10, 0.99) and child mean > parent mean. A parent at
    0.95 needs 0.99, not 1.05; a parent already at >= 0.99 cannot meet it by standing still.
    """
    target = min(parent + CLAIM_MIN_GAIN, CLAIM_CEILING)
    return child >= target - _EPS and child > parent + _EPS


def canary_holds(child_mean: float, parent_mean: float, margin: float) -> bool:
    """The canary floor: child mean >= parent mean - margin (0.20 by default)."""
    return child_mean >= parent_mean - margin - _EPS


def claimed_sum_improved(child: dict[str, float], parent: dict[str, float]) -> bool:
    """Final ``improved`` (without the canaries): sum of claimed means up by >= 0.10."""
    return sum(child.values()) - sum(parent[t] for t in child) >= IMPROVED_MIN_SUM_GAIN - _EPS


def node_score(means: dict[str, float]) -> float | None:
    """Mean over the panel (claimed + canary tasks) of the per-task mean score."""
    return sum(means.values()) / len(means) if means else None


def heldout_keep(child: dict[str, float], parent: dict[str, float]) -> tuple[bool, str]:
    """Held-out keep: sum of child means > parent sum + 0.10 and no task drops by >= 0.30."""
    tasks = sorted(child)
    missing = [t for t in tasks if t not in parent]
    if missing or not tasks:
        return False, f"no parent mean for {missing}" if missing else "no held-out tasks"
    gain = sum(child[t] for t in tasks) - sum(parent[t] for t in tasks)
    drops = [t for t in tasks if parent[t] - child[t] >= HELDOUT_MAX_TASK_DROP - _EPS]
    keep = gain > HELDOUT_MIN_SUM_GAIN + _EPS and not drops
    return keep, (f"sum gain {gain:+.2f} (needs > {HELDOUT_MIN_SUM_GAIN:.2f}); drops >= "
                  f"{HELDOUT_MAX_TASK_DROP:.2f}: {drops or 'none'}")


# --- R51: skip an escalation whose outcome is already certain ---------------------------------

def escalation_unreachable(child_scores, parent_scores, margin: float, escalate_k: int, *,
                           parent_redrawn: bool) -> str | None:
    """R51-2: the gate-record note when a tripped task cannot hold even in the best case, else
    None (escalate as before).

    Best case: every one of the ``escalate_k`` extra child samples scores 1.0, and (when the parent
    is resampled too, i.e. it has fewer than 6 samples) every parent resample scores 0:
    child_max = (child_sum + e) / (child_k + e), parent_min = parent_sum / (parent_k + e').
    Skipped only if child_max < parent_min - margin."""
    child = [float(v) for v in child_scores or []]
    parent = [float(v) for v in parent_scores or []]
    if escalate_k <= 0 or not child or not parent:
        return None
    child_max = (sum(child) + escalate_k) / (len(child) + escalate_k)
    parent_min = sum(parent) / (len(parent) + (escalate_k if parent_redrawn else 0))
    floor = parent_min - margin
    if child_max >= floor - 1e-9:
        return None
    return (f"escalation skipped: unreachable (child {sum(child):.2f}/{len(child)} -> max {child_max:.4f} "
            f"< lowest floor {floor:.4f} = parent min {parent_min:.4f} - {margin:.2f})")


# --- the parent's k samples -------------------------------------------------------------------

def ancestor_scores(start, get_node: Callable, jobs_of: Callable, task: str,
                    sample_scores: Callable) -> tuple[list[float], str]:
    """The nearest ancestor (``start`` first) job with >= 2 samples of ``task``: (scores, source).

    ``get_node(id)`` -> node with ``id``, ``parent_id``; ``jobs_of(node)`` -> its job dirs in
    preference order; ``sample_scores(job_dir)`` -> ``{task: [score, ...]}`` (the benchmark's
    ``EvolveHooks.sample_scores``). A job with fewer than 2 samples of the task is skipped: a
    single draw is not a rate and not a mean.
    """
    node, seen = start, set()
    while node is not None and node.id not in seen:
        seen.add(node.id)
        for job in jobs_of(node):
            try:
                scores = list((sample_scores(job) or {}).get(task) or [])
            except Exception:  # noqa: BLE001 — an unreadable job is skipped, not fatal
                scores = []
            if len(scores) >= 2:
                return [float(v) for v in scores], f"{str(node.id)[:8]}:{job}"
        if not getattr(node, "parent_id", None):
            break
        node = get_node(node.parent_id)
    return [], ""
