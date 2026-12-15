"""``lineage_results_root``: which results root the lineage readers scan.

None (the default): only this run's own ``reports_root`` (``self_evolve/*/state.db`` and
``*heldout*`` directly under it); a sibling run dir on the same lineage is not read, and nothing
is written outside ``reports_root``. Set: that directory is the shared results root
(``<root>/*/self_evolve/*/state.db``). The validator requires an existing directory.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from beagle.algorithms.darwinx.config import DarwinXConfig
from tests.unit import task_mean_support as tm
from tests.unit import test_repair_child_1124 as r52
from tests.unit import test_repair_lineage_wide_1124 as wide
from tests.unit.test_lineage_history_1124 import lineage_world  # noqa: F401 — the "world" fixture

pipeline = tm.pipeline                                    # puts the vendored ``evolve`` on the path
from evolve import lineage_history as lh
from evolve import tree


def _pipe(world, run: str, **cfg):
    pipe = tm.lineage_pipe(world["repo"], claimed=["069", "043"], lineage_history=True,
                           guard_canary_tasks=["028"], reports_root=world["results"] / run,
                           lineage_root_commit=world["root"], **cfg)
    pipe.parent_node = SimpleNamespace(id=f"{run}-root", commit_sha=world["root"], parent_id=None,
                                       job_log_path=None)
    pipe._parent_ksample_scores = lambda task: ([0.6] * 5, "stub")
    return pipe


def _files(root):
    return sorted(str(p) for p in root.rglob("*"))


def test_unset_reads_only_the_own_reports_root(world, tmp_path) -> None:
    pipe = _pipe(world, "chrome2b")
    assert pipe._results_root() == world["results"] / "chrome2b"
    outside = [p for p in _files(tmp_path) if not p.startswith(str(world["results"] / "chrome2b"))]
    pipe._compute_lineage_history(1)
    # chrome2 (aaaa0001) and chrome3 (cccc0001) are sibling run dirs on the same lineage: not read.
    assert {a.node for a in pipe._lineage_history_attempts} == {"bbbb0001"}
    assert "aaaa0001" not in pipe._lineage_history_text and "cccc0001" not in pipe._lineage_history_text
    assert [p for p in _files(tmp_path) if not p.startswith(str(world["results"] / "chrome2b"))] == outside


def test_set_scans_every_run_dir_under_it(world) -> None:
    pipe = _pipe(world, "chrome2b", lineage_results_root=str(world["results"]))
    assert pipe._results_root() == world["results"]
    pipe._compute_lineage_history(1)
    assert {a.node for a in pipe._lineage_history_attempts} == {"aaaa0001", "bbbb0001", "cccc0001"}


def test_state_dbs_reads_both_shapes(world) -> None:
    results = world["results"]
    own = tree.db_path_for(results / "chrome2b", "chrome2b")
    assert lh.state_dbs(results / "chrome2b") == [own]
    assert lh.state_dbs(results) == sorted(tree.db_path_for(results / n, n)
                                           for n in ("chrome2", "chrome2b", "chrome3"))
    assert lh.lineage_child_jobs(results / "chrome2", root_commit=world["root"],
                                 repos=[str(world["repo"])])[0][0] == "aaaa0001"
    assert {n for n, _job in lh.lineage_child_jobs(results, root_commit=world["root"],
                                                   repos=[str(world["repo"])])} == {"aaaa0001", "cccc0001"}


def test_recomputed_gate_finds_the_campaign_in_both_shapes(world) -> None:
    results = world["results"]
    db = tree.db_path_for(results / "chrome3", "chrome3")
    seen = []

    def recompute_rows(results_root, campaign, node_id, *, pipeline_id, iteration):
        seen.append((results_root, campaign))
        return ([("069", "claimed", [0.6] * 5, [0.6] * 5, 0)],)

    for root in (results / "chrome3", results):
        assert lh.recomputed_gate(root, db, "cccc0001", "p-cccc0001", 1, recompute_rows=recompute_rows)
    assert seen == [(results.resolve(), "chrome3")] * 2


def test_unset_repair_plan_does_not_read_a_sibling_run(tmp_path, caplog) -> None:
    pipe_a, _repo, _tried = r52._world(tmp_path)         # A's near miss lives in tmp_path/reports
    pipe_b = wide._campaign_b(tmp_path, pipe_a)
    pipe_b.cfg.lineage_results_root = None               # B scans only its own reportsB
    with caplog.at_level(logging.INFO):
        assert pipe_b._repair_plan() is None
    assert "miss0001" not in caplog.text


def test_validator_requires_an_existing_directory(tmp_path) -> None:
    assert DarwinXConfig(lineage_results_root=str(tmp_path)).lineage_results_root == str(tmp_path)
    with pytest.raises(ValidationError, match="lineage_results_root must be an existing directory"):
        DarwinXConfig(lineage_results_root=str(tmp_path / "missing"))
    (tmp_path / "file").write_text("x")
    with pytest.raises(ValidationError, match="lineage_results_root must be an existing directory"):
        DarwinXConfig(lineage_results_root=str(tmp_path / "file"))
