"""R56: baseline_from accepts a job whose commit is the base's direct parent when the commit
between them changes only lineage bookkeeping files (HELDOUT.json, SEEN.json, */PROVENANCE.json
under the evolvee's skill root: ``LineageFiles.is_bookkeeping``).

Ported from osworld-v2 (tests/unit/test_baseline_from_bookkeeping_1124.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from beagle.algorithms.darwinx import baseline_from as bf
from beagle.algorithms.darwinx.vendor.evolve.lineage_files import LineageFiles
from tests.unit import task_mean_support as tm
from tests.unit import test_baseline_from_1123 as r30

BOOKKEEPING = LineageFiles("memory").is_bookkeeping


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "evolvee"
    (repo / "memory" / "chrome").mkdir(parents=True)
    tm.git(repo, "init", "-q")
    (repo / "memory" / "chrome" / "SKILL.md").write_text("# chrome\n")
    (repo / "memory" / "HELDOUT.json").write_text('{"tasks": ["002"]}\n')
    tm.git(repo, "add", "-A")
    tm.git(repo, "commit", "-q", "-m", "K")
    k = tm.git(repo, "rev-parse", "HEAD")

    def commit(files: dict[str, str], msg: str, base: str) -> str:
        tm.git(repo, "checkout", "-q", "--detach", base)
        for rel, body in files.items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(body)
        tm.git(repo, "add", "-A")
        tm.git(repo, "commit", "-q", "-m", msg)
        return tm.git(repo, "rev-parse", "HEAD")

    b = commit({"memory/HELDOUT.json": '{"tasks": ["034"]}\n', "memory/chrome/PROVENANCE.json": "{}\n"},
               "bookkeeping: 002 -> 034", k)
    skill = commit({"memory/chrome/SKILL.md": "# chrome\n- more\n"}, "skill edit", k)
    grand = commit({"memory/SEEN.json": "{}\n"}, "second bookkeeping", b)
    return {"repo": str(repo), "k": k, "b": b, "skill": skill, "grand": grand}


def _check(tmp_path, world, base, **kw):
    job = r30._job(tmp_path / "job_k", sha=world["k"])
    args = {"repo": world["repo"], "bookkeeping": BOOKKEEPING}
    args.update(kw)
    return bf.check(str(job), root_sha=base, tasks=r30.TASKS, k=r30.K, hooks=r30.HOOKS, **args)


def test_a_direct_parent_with_a_heldout_only_diff_is_accepted(tmp_path, repo) -> None:
    lines = _check(tmp_path, repo, repo["b"])
    assert (f"baseline_from commit {repo['k']} is the bookkeeping parent of {repo['b']} "
            "(files: memory/HELDOUT.json memory/chrome/PROVENANCE.json): ok") in lines


def test_a_skill_md_in_the_diff_is_refused(tmp_path, repo) -> None:
    with pytest.raises(bf.BaselineFromError, match="changes memory/chrome/SKILL.md"):
        _check(tmp_path, repo, repo["skill"])


def test_a_grandparent_is_refused(tmp_path, repo) -> None:
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        _check(tmp_path, repo, repo["grand"])


def test_without_a_repo_or_a_bookkeeping_rule_the_rule_stays_strict(tmp_path, repo) -> None:
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        _check(tmp_path, repo, repo["b"], repo=None)
    with pytest.raises(bf.BaselineFromError, match="is not the root commit"):
        _check(tmp_path / "x", repo, repo["b"], bookkeeping=None)


def test_the_launcher_and_the_precursor_pass_the_repo() -> None:
    root = Path(bf.__file__).parent
    assert 'repo=str(getattr(source, "repo", "") or "") or None' in (root / "_launch.py").read_text()
    src = (root / "vendor" / "evolve" / "pipeline.py").read_text()
    assert "bookkeeping=self._lineage_files().is_bookkeeping" in src and "# R56: bookkeeping parent" in src
