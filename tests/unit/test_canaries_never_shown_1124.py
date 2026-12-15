"""R47: canaries, held-out, pending and teacher_exclude tasks never reach the proposer as
lineage-history rows. Ported from osworld-v2; the teacher, sandbox-instruction and launcher
parts belong to commit 4 / PR3.
"""
from __future__ import annotations

from tests.unit import task_mean_support as tm
from tests.unit.test_lineage_history_1124 import collect, lineage_world  # noqa: F401  (fixture)

ACTIVE = ["070", "072", "098", "009"]
CANARIES = ["028", "030", "045", "068"]
HELDOUT = ["024", "056", "074", "081", "083", "002", "005", "013", "017", "020"]


def _pipe(*, teacher_exclude=()):
    return tm.lineage_pipe(None, claimed=ACTIVE, lineage_history=True, guard_canary_tasks=list(CANARIES),
                           lineage_heldout_tasks=list(HELDOUT), lineage_heldout_pending=[],
                           teacher_exclude=list(teacher_exclude))


def test_canaries_heldout_and_teacher_exclude_are_excluded() -> None:
    excluded = _pipe(teacher_exclude=["034"])._proposer_excluded()
    assert set(CANARIES) <= excluded and set(HELDOUT) <= excluded and "034" in excluded
    assert not set(ACTIVE) & excluded


def test_lineage_rows_of_a_canary_and_an_excluded_task_are_hidden(world) -> None:
    attempts = collect(world, hide=["028", "043"])                    # a canary and an excluded task
    rows = {row[0] for a in attempts for row in a.gate}
    assert rows == {"069"}
    a = next(x for x in attempts if x.node == "aaaa0001")
    assert a.reason == "gate down: 069 0.500<0.530"


def test_this_runs_canaries_are_shown_numbers_only(world) -> None:
    attempts = collect(world, mark=["028"])
    roles = {role for a in attempts for task, role, _c, _p in a.gate if task == "028"}
    assert roles == {"canary (canary here: numbers only)"}
