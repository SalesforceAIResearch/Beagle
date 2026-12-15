"""R27: sandbox exposure in SEEN, HELDOUT.json freeze / inherit / conflict, scan exemptions.

Ported from osworld-v2 against core ``evolve/lineage_files.py``. Not ported here: the stage
tests that move the lineage files out of the proposer sandbox (``_run_proposer`` /
``_hide_lineage_files``, PR3), teacher selection (commit 4), the launcher preflight, harvest and
self-contrast void episodes (OSWorld plugin / commit 4) and the HANDOVER text. The sandbox below
is built by hand in the ``context/{failing,teachers,instructions}`` layout the sandbox writes.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import generalization
from evolve.lineage_files import LineageFiles, drop_files

LF = LineageFiles("memory", base_task=tm.FakeHooks().base_task_id)
CHROME1_HELDOUT = ["009", "024", "045", "056", "068", "070", "074", "081", "083", "098"]
ROW = {"kind": "claimed", "node": "n0", "pipeline": "p0", "trace_path": "x"}


def _pipe(repo: Path, *, heldout=None, claimed=("072",)):
    return tm.lineage_pipe(repo, claimed=claimed, lineage_heldout_tasks=heldout,
                           lineage_heldout_source="pre-declared list", lineage_history=True,
                           guard_canary_tasks=["028", "030"])


# --- 2a. what the sandbox held ---------------------------------------------------------------

def _sandbox(tmp_path: Path) -> Path:
    root = tmp_path / "sb"
    for sample in ("072__s0", "072__s3", "028__s1"):
        d = root / "context" / "failing" / sample
        d.mkdir(parents=True)
        (d / "traj.jsonl").write_text("{}\n")
    (root / "context" / "teachers" / "045").mkdir(parents=True)
    (root / "context" / "teachers" / "045" / "trace.md").write_text("# teacher\n")
    (root / "context" / "instructions").mkdir(parents=True)
    for task in ("072", "028", "030", "045"):
        (root / "context" / "instructions" / f"{task}.txt").write_text("x\n")
    return root


def test_every_task_with_a_file_in_the_sandbox_gets_an_entry(tmp_path) -> None:
    rows = LF.sandbox_entries(_sandbox(tmp_path), claimed=["072"], node="n1", pipeline="p1")
    assert sorted({(t, r["kind"]) for t, r in rows}) == [
        ("028", "canary"), ("030", "instruction"), ("045", "teacher"), ("072", "claimed")]
    assert len([r for t, r in rows if t == "072"]) == 2        # both traces, not only the included one


def test_seen_is_checked_against_the_sandbox_file_list(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path)
    pipe = _pipe(repo)
    pipe._sandbox_exposure = LF.sandbox_entries(_sandbox(tmp_path), claimed=["072"], node="n1", pipeline="p1")
    pipe._seen_pending = []                                   # nothing queued: every exposure is a gap
    tm.commit(repo)
    pipe._write_seen(base)
    reasons, details = pipe._seen_lint()
    assert reasons == ["memory/SEEN.json: 4 prompt item(s) without a seen entry"]
    assert "memory/SEEN.json: missing instruction:030" in details
    # The normal path queues the exposure and is consistent.
    repo2, base2 = tm.skill_repo(tmp_path / "second")
    pipe2 = _pipe(repo2)
    pipe2._note_sandbox_exposure(_sandbox(tmp_path / "again"))
    tm.commit(repo2)
    pipe2._write_seen(base2)
    assert pipe2._seen_lint() == ([], [])
    assert {r["kind"] for r in LF.load(repo2)["030"]} == {"instruction"}


# --- 2b. proposer writes ---------------------------------------------------------------------

def test_a_file_the_proposer_wrote_during_a_stage_is_tamper(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.seen_rel: LF.dumps({"043": [ROW]})})
    pipe = _pipe(repo)
    pipe._lineage_tamper = {LF.heldout_rel}        # what the PR3 sandbox records
    tm.commit(repo)
    pipe._write_seen(base)
    reasons, details = pipe._seen_lint()
    assert reasons[0] == "memory/SEEN.json: edited by the proposer (the pipeline owns it)"
    assert "memory/HELDOUT.json: written by the proposer during a stage" in details


def test_scan_exemptions_cover_both_lineage_files_and_provenance() -> None:
    for rel in LF.files + ("memory/chrome/PROVENANCE.json",):
        diff = f"+++ b/{rel}\n" + '+{"tasks": ["072", "009"], "trace_path": "results/x/traj.jsonl"}\n'
        kept = drop_files(diff, lambda path: not LF.is_bookkeeping(path))
        assert generalization.scan_diff(kept, claimed_tasks=["072"], test_outputs=[]) == []


# --- 3a/c. HELDOUT.json ----------------------------------------------------------------------

def test_heldout_is_frozen_from_the_config_in_the_first_child_commit(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path)
    pipe = _pipe(repo, heldout=CHROME1_HELDOUT)
    tm.commit(repo)
    pipe._write_seen(base)
    held = LF.parse_heldout(tm.git(repo, "show", f"HEAD:{LF.heldout_rel}"))
    assert held == {"tasks": CHROME1_HELDOUT, "frozen_at": "4092beac", "source": "pre-declared list"}
    assert pipe._seen_lint() == ([], [])


def test_heldout_is_inherited_unchanged(tmp_path) -> None:
    frozen = LF.dumps_heldout(CHROME1_HELDOUT, frozen_at="4092beac", source="pre-declared list")
    repo, base = tm.skill_repo(tmp_path, {LF.heldout_rel: frozen})
    pipe = _pipe(repo)                                         # a child: no config set needed
    tm.commit(repo, body="# chrome\n- y\n")
    pipe._write_seen(base)
    assert tm.git(repo, "show", f"HEAD:{LF.heldout_rel}") + "\n" == frozen
    assert pipe._lineage_heldout() == CHROME1_HELDOUT


def test_a_config_set_that_differs_from_the_inherited_one_is_refused(tmp_path) -> None:
    frozen = LF.dumps_heldout(CHROME1_HELDOUT, frozen_at="4092beac", source="s")
    repo, _ = tm.skill_repo(tmp_path, {LF.heldout_rel: frozen})
    refused = _pipe(repo, heldout=CHROME1_HELDOUT[:-1])
    calls = []
    refused._write_decision = lambda i, line: calls.append(line)
    refused._persist_iteration_outcome = lambda outcome, **kw: calls.append(kw["outcome_name"])
    outcome = SimpleNamespace(reason=None)
    assert refused._stop_for_heldout(1, outcome) is True
    assert outcome.reason == "heldout_conflict" and calls == ["reject heldout_conflict", "heldout_conflict"]
    assert _pipe(repo, heldout=list(reversed(CHROME1_HELDOUT)))._stop_for_heldout(1, outcome) is False


def test_another_lineage_without_heldout_json_has_no_set(tmp_path) -> None:
    other, _ = tm.skill_repo(tmp_path / "vanilla")
    assert _pipe(other)._lineage_heldout() == []
    assert _pipe(other, heldout=["009"])._lineage_heldout() == ["009"]      # the config's, until frozen


def test_the_pipeline_runs_the_heldout_check_only_when_configured() -> None:
    src = Path(pipeline.__file__).read_text(encoding="utf-8")
    assert "if self._heldout_check_on() and self._stop_for_heldout(i, outcome):" in src


# --- R28 follow-up: the lineage fields stay off the driver env -------------------------------

def test_lineage_fields_stay_off_the_driver_env() -> None:
    from beagle.algorithms.darwinx.config import DarwinXConfig
    cfg = DarwinXConfig(lineage_heldout_tasks=CHROME1_HELDOUT, lineage_heldout_source="pre-declared list")
    assert cfg.lineage_heldout_tasks == CHROME1_HELDOUT
    env = cfg.to_driver_env()
    assert "DARWINX_GATE_HELDOUT_TASKS" not in env and not any("009" in v for v in env.values())
    pipe_fields = pipeline.PipelineConfig.__dataclass_fields__
    assert "lineage_heldout_tasks" in pipe_fields and "heldout_tasks" not in pipe_fields
