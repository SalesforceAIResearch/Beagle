"""R46.2: pending held-out tasks never reach the proposer; a configured append to HELDOUT.json
happens once, only for unseen tasks.

Ported from osworld-v2. Teacher and self-contrast exclusion (commit 4) and the launcher line
(campaign_rules, launcher output) are not ported here.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.unit import task_mean_support as tm
from tests.unit import test_lineage_files_1123 as r27
from tests.unit.test_lineage_history_1124 import collect, lineage_world  # noqa: F401  (fixture)

LF = r27.LF
FROZEN = ["024", "056", "074", "081", "083"]
PENDING = ["002", "005", "013"]


def _pipe(repo, *, append=(), claimed=("072",), heldout=FROZEN):
    pipe = r27._pipe(repo, heldout=list(heldout), claimed=claimed)
    pipe.cfg.lineage_heldout_pending = list(PENDING)
    pipe.cfg.lineage_heldout_append = list(append)
    calls: list[str] = []
    pipe._write_decision = lambda i, line: calls.append(line)
    pipe._persist_iteration_outcome = lambda outcome, **kw: calls.append(kw["outcome_name"])
    pipe._lineage_seen = dict          # R50-4: no other lineage node in these tests
    return pipe, calls


def _frozen() -> str:
    return LF.dumps_heldout(FROZEN, frozen_at="root", source="frozen list")


def test_pending_is_excluded_like_heldout(tmp_path) -> None:
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: _frozen()})
    pipe, _ = _pipe(repo)
    # R47: canaries (028 030 in this pipe) are excluded too.
    assert pipe._proposer_excluded() == set(FROZEN) | set(PENDING) | {"028", "030"}


@pytest.mark.parametrize("claimed", [("002",), ("024",)])
def test_a_pending_or_heldout_task_cannot_be_claimed(tmp_path, claimed) -> None:
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: _frozen()})
    pipe, _calls = _pipe(repo, claimed=claimed)
    outcome = SimpleNamespace(reason=None)
    assert pipe._stop_for_heldout(1, outcome) is True
    assert outcome.reason == f"heldout_claimed: {claimed[0]}"


def test_an_unseen_append_is_written_once(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.heldout_rel: _frozen(), LF.seen_rel: "{}\n"})
    pipe, _ = _pipe(repo, append=["002", "013"])
    assert pipe._stop_for_heldout(1, SimpleNamespace(reason=None)) is False
    assert pipe._heldout_plan == {"append": ["002", "013"]}
    tm.commit(repo, body="# chrome\n- z\n")
    pipe._write_seen(base)
    held = json.loads(tm.git(repo, "show", f"HEAD:{LF.heldout_rel}"))
    assert held["tasks"] == sorted(FROZEN + ["002", "013"])
    assert held["appended"] == [{"tasks": ["002", "013"], "at": "n1", "source": "pre-declared list"}]
    # The next node inherits the appended set unchanged: no second append.
    nxt, _ = _pipe(repo, append=["002", "013"])
    assert nxt._stop_for_heldout(2, SimpleNamespace(reason=None)) is False
    assert nxt._heldout_plan == {"append": []}


def test_a_seen_append_task_is_refused(tmp_path) -> None:
    seen_json = json.dumps({"013": [{"kind": "claimed", "node": "x", "pipeline": "p", "trace_path": None}]})
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: _frozen(), LF.seen_rel: seen_json})
    pipe, calls = _pipe(repo, append=["002", "013"])
    outcome = SimpleNamespace(reason=None)
    assert pipe._stop_for_heldout(1, outcome) is True
    assert outcome.reason == "heldout_append_seen: 013" and "heldout_append_seen" in calls


@pytest.mark.parametrize("inherited,append,reason", [
    (FROZEN + ["005"], ["002"], "heldout_conflict"),          # an earlier, different append
    (FROZEN[:-1], [], "heldout_conflict"),                    # the frozen set changed
    (FROZEN, ["999"], "heldout_append_not_pending: 999"),      # append outside pending
])
def test_any_other_change_is_refused(tmp_path, inherited, append, reason) -> None:
    held = LF.dumps_heldout(inherited, frozen_at="root", source="s")
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: held})
    pipe, _ = _pipe(repo, append=append)
    outcome = SimpleNamespace(reason=None)
    assert pipe._stop_for_heldout(1, outcome) is True and outcome.reason == reason


def test_lineage_history_hides_pending_tasks(world) -> None:
    attempts = collect(world, hide=["069"])
    a = next(x for x in attempts if x.node == "aaaa0001")
    assert "069" not in {row[0] for row in a.gate} and "069" not in a.reason
    assert a.reason == "gate down: 043 0.790<0.900"


def test_config_fields() -> None:
    from beagle.algorithms.darwinx.config import DarwinXConfig
    cfg = DarwinXConfig(lineage_heldout_pending=PENDING, lineage_heldout_append=["002"])
    assert cfg.lineage_heldout_pending == PENDING and cfg.lineage_heldout_append == ["002"]
