"""A sandbox deny puts the worktree back to the pre-iteration commit (``proposer_sandbox``).

Ported from osworld-v2's test_sandbox_rollback_1120, adapted: the cleaned trees are the skill
directory plus the lane trees from the benchmark's ``lane_scope`` (osworld-v2 hard-coded
``memory/``, ``harness/`` and ``env/``).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.unit import sandbox_support as ss


def test_fake_breach_resets_tracked_and_untracked_edits(tmp_path: Path) -> None:
    monet, sha = ss.evolvee(tmp_path, "harness", "env", "other")
    (monet / "memory" / "README.md").write_text("dirty\n", encoding="utf-8")
    (monet / "memory" / "SKILL.md").write_text("untracked\n", encoding="utf-8")
    (monet / "harness" / "extra.py").write_text("x\n", encoding="utf-8")
    (monet / "other" / "kept.txt").write_text("outside the sandbox layout\n", encoding="utf-8")

    pipe = ss.stage_pipe(tmp_path, monet, hooks=ss.SandboxHooks(lanes=ss.LANES))
    pipe._pre_iter_sha = sha
    outcome = SimpleNamespace()
    assert pipe._stop_for_sandbox(1, outcome, "deny") is True
    assert ss.git(monet, "rev-parse", "HEAD") == sha
    assert (monet / "memory" / "README.md").read_text(encoding="utf-8") == "seed\n"
    assert not (monet / "memory" / "SKILL.md").exists()
    assert not (monet / "harness" / "extra.py").exists()
    assert (monet / "other" / "kept.txt").exists()
    assert outcome.reverted is True
    assert outcome.reason == "sandbox_breach"
    assert pipe.decisions == ["reject sandbox_breach"]


def test_default_hooks_clean_the_skill_directory_only(tmp_path: Path) -> None:
    monet, sha = ss.evolvee(tmp_path, "harness")
    (monet / "memory" / "SKILL.md").write_text("untracked\n", encoding="utf-8")
    (monet / "harness" / "extra.py").write_text("x\n", encoding="utf-8")
    pipe = ss.stage_pipe(tmp_path, monet)
    pipe._pre_iter_sha = sha
    assert pipe._stop_for_sandbox(1, SimpleNamespace(), "ineffective") is True
    assert not (monet / "memory" / "SKILL.md").exists()
    assert (monet / "harness" / "extra.py").exists()
    assert pipe.decisions == ["reject sandbox_not_effective"]
