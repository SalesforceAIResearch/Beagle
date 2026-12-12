"""R52 (commit 3 deferred the traces): with ``near_miss_repair`` the repair block ends with
``hooks.proposer_traces("repair")`` for the broken tasks: up to two failing samples of the
rejected child's job and one passing parent sample each. Default hooks: commit 3's block as is."""
from __future__ import annotations

from tests.unit import task_mean_support as tm


def _pipe(tmp_path, hooks):
    repo, base = tm.skill_repo(tmp_path)
    tried = tm.commit(repo)
    p = tm.lineage_world(tmp_path / "w", parent_scores={"075": [1.0, 0.0, 1.0]}, near_miss_repair=True,
                         lineage_history=True)
    p.worktree.monet_dir = str(repo)
    p.parent_node.commit_sha = base
    p._hooks = hooks
    child = tm.sample_job(tmp_path / "w" / "jobs" / "mini", {"075": [0.0, 1.0, 0.25, 0.0]})
    plan = {"node": "abcdef0123", "tasks": ["075"], "tried": tried, "gate": [], "mini_job": str(child)}
    return p, plan


def test_the_block_ends_with_the_repair_traces(tmp_path) -> None:
    p, plan = _pipe(tmp_path, tm.TraceHooks())
    text = p._repair_block(plan)
    (name, ctx), = p.hooks.calls
    assert name == "repair" and ctx["tasks"] == ["075"]
    assert [r[1] for r in ctx["child_rows"]["075"]] == ["075__s0", "075__s2"]
    assert [r[1] for r in ctx["base_rows"]["075"]] == ["075__s0"]
    assert text.endswith("#### repair task 075 CHILD-FAILED sample 075__s0\n"
                         "#### repair task 075 CHILD-FAILED sample 075__s2\n"
                         "#### repair task 075 BASE-PASSED sample 075__s0")
    assert [x["sample"] for x in p._repair_pieces] == ["075__s0", "075__s2", "075__s0"]
    assert text.startswith("### Repair child of abcdef01")


def test_default_hooks_leave_the_block_as_commit_3_built_it(tmp_path) -> None:
    p, plan = _pipe(tmp_path, tm.FakeHooks())
    text = p._repair_block(plan)
    assert "#### repair" not in text and p._repair_pieces == []
    assert text.rstrip().endswith("```")                          # the skill diff closes the block
