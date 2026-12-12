"""R50: lineage root from config; tiered lineage history (3 full, older compact <= 800 chars)."""
from __future__ import annotations

import re
from types import SimpleNamespace

from tests.unit import task_mean_support as tm
from tests.unit.test_lineage_history_1124 import collect, lh, lineage_world  # noqa: F401  (fixture)


def test_a_campaign_rooted_at_k_with_the_config_root_lists_both_generations(world) -> None:
    # chrome3 in the fixture is rooted at a1 (= K, a child of R); its node cccc0001 has parent K.
    own = collect(world, root_commit=world["a1"])
    assert {a.node for a in own} == {"cccc0001"}                      # without the config: R's children drop out
    wide = collect(world, root_commit=world["root"])
    assert {a.node for a in wide} == {"aaaa0001", "bbbb0001", "cccc0001"}


def test_the_pipeline_uses_lineage_root_commit_when_set() -> None:
    pipe = tm.lineage_pipe(None, lineage_root_commit="r" * 40)
    pipe.parent_node = SimpleNamespace(id="k", parent_id=None, commit_sha="k" * 40)
    assert pipe._lineage_root_commit() == "r" * 40
    pipe.cfg.lineage_root_commit = None
    assert pipe._lineage_root_commit() == "k" * 40
    from beagle.algorithms.darwinx.config import DarwinXConfig
    assert DarwinXConfig(lineage_root_commit="r" * 40).lineage_root_commit == "r" * 40


def _attempt(n: int) -> lh.Attempt:
    diff = "diff --git a/memory/chrome/SKILL.md b/memory/chrome/SKILL.md\n" + "".join(
        f" ## {k}. Section {k}\n+line {'x' * 70}\n" for k in range(60))
    return lh.Attempt(node=f"node{n:04d}", campaign="c", parent="p", parent_commit="R", tried_commit=f"t{n}",
                      outcome="gate rejected", reason=f"gate down: 069 0.{n}<0.5", created_at=f"2026-11-24T0{n}:00",
                      gate=[("069", "claimed", [0.4] * 5, [0.6] * 5), ("028", "canary", [1.0] * 5, [1.0] * 5)],
                      diff=diff[:6000])


def test_eight_same_parent_nodes_all_listed_three_full_five_compact() -> None:
    attempts = [_attempt(n) for n in range(1, 9)]
    text, shown = lh.render(attempts, same_parent_commit="R")
    assert shown == 8 and len(text) <= lh.BLOCK_CAP and "cut at" not in text
    entries = re.split(r"\n\n(?=#### node )", text)[1:]
    full = [e for e in entries if "(compact)" not in e.splitlines()[0]]
    compact = [e for e in entries if "(compact)" in e.splitlines()[0]]
    assert [e.split()[2] for e in full] == ["node0008", "node0007", "node0006"]      # most recent three
    assert len(compact) == 5 and all(len(e) <= lh.COMPACT_CAP for e in compact)
    assert all("Skill diff vs its parent" in e for e in full)
    assert all("| 069 | claimed |" in e and "Skill sections in its diff: ## 0. Section 0" in e
               for e in compact)
