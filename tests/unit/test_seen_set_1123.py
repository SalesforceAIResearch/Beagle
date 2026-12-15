"""R25: SEEN.json -- inheritance, prompt/SEEN consistency, held-out conflicts, proposer edits.

Ported from osworld-v2 against core ``evolve/lineage_files.py`` (task ids normalised by the
FakeHooks ``base_task_id``). Dropped as campaign-coupled: the OSWorld edit_lint check, the
evaluate seen column / task record, the launcher preflight, the HANDOVER text and the episode
skill loader.
"""
from __future__ import annotations

from pathlib import Path

from tests.unit import task_mean_support as tm

pipeline = tm.pipeline
from evolve import generalization
from evolve.lineage_files import LineageFiles, drop_files

LF = LineageFiles("memory", base_task=tm.FakeHooks().base_task_id)
PARENT_ROW = {"kind": "claimed", "node": "n0", "pipeline": "p0", "trace_path": "/r/043__s1/traj.jsonl"}
PIECES = [
    {"task": "072", "sample": "072__s2", "traj": "/r/072__s2/traj.jsonl", "included": True},
    {"task": "075", "sample": "075__s0", "traj": "/r/075__s0/traj.jsonl", "included": False},
]
TEACHERS = [("045", Path("/t/045/traj.jsonl"))]


# --- the module ------------------------------------------------------------------------------

def test_paths_follow_the_root() -> None:
    assert LF.files == ("memory/SEEN.json", "memory/HELDOUT.json")
    assert LineageFiles("").files == ("SEEN.json", "HELDOUT.json")
    assert LF.is_bookkeeping("memory/chrome/PROVENANCE.json") and not LF.is_bookkeeping("x/PROVENANCE.json")
    assert not LF.is_bookkeeping("memory/chrome/SKILL.md")


def test_default_base_task_is_identity() -> None:
    assert LineageFiles().base_task("072__s3") == "072__s3"
    assert LF.base_task("072__s3") == "072"


def test_prompt_entries_cover_included_traces_and_teachers_only() -> None:
    rows = LF.prompt_entries(PIECES, TEACHERS, node="n1", pipeline="p1")
    assert [(t, r["kind"]) for t, r in rows] == [("072", "claimed"), ("045", "teacher")]
    assert rows[0][1] == {"kind": "claimed", "node": "n1", "pipeline": "p1",
                          "trace_path": "/r/072__s2/traj.jsonl"}


def test_merge_inherits_the_parent_and_never_duplicates() -> None:
    parent = {"043": [PARENT_ROW]}
    rows = LF.prompt_entries(PIECES, TEACHERS, node="n1", pipeline="p1")
    child = LF.merge(parent, rows + rows)
    assert child["043"] == [PARENT_ROW]
    assert len(child["072"]) == 1 and len(child["045"]) == 1
    assert parent == {"043": [PARENT_ROW]}          # the parent's dict is not changed


def test_trace_stats_row_without_a_seen_entry_is_a_gap() -> None:
    data = LF.merge({}, LF.prompt_entries([], TEACHERS, node="n1", pipeline="p1"))
    assert LF.missing(data, PIECES, ["045"]) == ["claimed:072"]
    assert LF.missing(data, PIECES, ["045", "009"]) == ["claimed:072", "teacher:009"]
    full = LF.merge(data, LF.prompt_entries(PIECES, [], node="n1", pipeline="p1"))
    assert LF.missing(full, PIECES, ["045"]) == []


def test_heldout_conflicts_use_base_ids() -> None:
    data = {"072": [PARENT_ROW], "043": []}
    assert LF.heldout_conflicts(["009", "072__s3", "043"], data) == ["072"]


def test_task_name_scan_skips_the_pipeline_file_once_dropped() -> None:
    diff = ("diff --git a/memory/SEEN.json b/memory/SEEN.json\n--- a/memory/SEEN.json\n"
            "+++ b/memory/SEEN.json\n@@ -1 +1,2 @@\n"
            '+  "072": [{"kind": "claimed", "trace_path": "results/x/072__s2/traj.jsonl"}]\n'
            "diff --git a/memory/chrome/SKILL.md b/memory/chrome/SKILL.md\n--- a/memory/chrome/SKILL.md\n"
            "+++ b/memory/chrome/SKILL.md\n@@ -1 +1,2 @@\n+- open the menu\n")
    assert generalization.scan_diff(diff, claimed_tasks=["072"], test_outputs=[])   # MAIN: a hit
    kept = drop_files(diff, lambda path: not LF.is_bookkeeping(path))
    assert "SEEN.json" not in kept and "+- open the menu" in kept
    assert generalization.scan_diff(kept, claimed_tasks=["072"], test_outputs=[]) == []


# --- the pipeline ----------------------------------------------------------------------------

def _pipe(repo: Path, pieces=PIECES, teachers=TEACHERS):
    pipe = tm.lineage_pipe(repo, lineage_history=True)
    pipe.parent_node.id = "n0"
    pipe._failing_pieces = list(pieces)
    pipe._skill_teacher_files = list(teachers)
    pipe._skill_teacher_tasks = [t for t, _p in teachers]
    return pipe


def test_child_inherits_parent_seen_and_appends_its_prompt(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.seen_rel: LF.dumps({"043": [PARENT_ROW]})})
    pipe = _pipe(repo)
    pipe._note_seen_prompt()
    tm.commit(repo)
    pipe._write_seen(base)
    committed = LF.parse(tm.git(repo, "show", f"HEAD:{LF.seen_rel}"))
    assert committed["043"] == [PARENT_ROW]
    assert [r["kind"] for r in committed["072"]] == ["claimed"]
    assert [r["kind"] for r in committed["045"]] == ["teacher"]
    assert "075" not in committed                   # included=no
    assert pipe._seen_lint() == ([], [])
    assert tm.git(repo, "status", "--porcelain") == ""


def test_a_root_without_seen_starts_empty(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path)
    pipe = _pipe(repo)
    pipe._note_seen_prompt()
    tm.commit(repo)
    pipe._write_seen(base)
    assert set(LF.load(repo)) == {"072", "045"}


def test_entries_from_an_earlier_rejected_iteration_are_kept(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.seen_rel: "{}\n"})
    pipe = _pipe(repo, pieces=[PIECES[0]], teachers=[])
    pipe._note_seen_prompt()                         # iteration 1 (rejected, no commit)
    pipe._failing_pieces = [dict(PIECES[0], task="043", traj="/r/043__s0/traj.jsonl")]
    pipe._note_seen_prompt()                         # iteration 2
    tm.commit(repo)
    pipe._write_seen(base)
    assert set(LF.load(repo)) == {"072", "043"}


def test_prompt_content_missing_from_seen_rejects(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.seen_rel: "{}\n"})
    pipe = _pipe(repo)
    # The prompt had these traces, but nothing was queued for SEEN (a bookkeeping bug).
    tm.commit(repo)
    pipe._write_seen(base)
    reasons, details = pipe._seen_lint()
    assert reasons == ["memory/SEEN.json: 2 prompt item(s) without a seen entry"]
    assert details == ["memory/SEEN.json: missing claimed:072", "memory/SEEN.json: missing teacher:045"]


def test_a_proposer_edit_of_seen_is_rejected_and_overwritten(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path, {LF.seen_rel: LF.dumps({"043": [PARENT_ROW]})})
    pipe = _pipe(repo)
    pipe._note_seen_prompt()
    tm.commit(repo, LF.seen_rel, "{}\n")             # the proposer wipes the parent's set
    pipe._write_seen(base)
    reasons, _ = pipe._seen_lint()
    assert reasons == ["memory/SEEN.json: edited by the proposer (the pipeline owns it)"]
    assert LF.load(repo)["043"] == [PARENT_ROW]


def test_seen_lives_at_the_checkout_root_without_a_skill_directory(tmp_path) -> None:
    repo, base = tm.skill_repo(tmp_path)
    pipe = _pipe(repo)
    pipe._skill_root = lambda: ""
    pipe._note_seen_prompt()
    tm.commit(repo)
    pipe._write_seen(base)
    assert set(LineageFiles("").load(repo)) == {"072", "045"}
    assert not (repo / "memory" / "SEEN.json").exists()


def test_skill_root_comes_from_the_skill_path_markers(monkeypatch) -> None:
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    monkeypatch.setenv("DARWINX_GATE_SKILL_PATH_MARKERS", "skill.md,memory/")
    assert pipe._skill_root() == "memory" and pipe._skill_pathspec() == "memory/*/SKILL.md"
    monkeypatch.setenv("DARWINX_GATE_SKILL_PATH_MARKERS", "/skills/")
    assert pipe._skill_root() == ""
    monkeypatch.delenv("DARWINX_GATE_SKILL_PATH_MARKERS")
    assert pipe._skill_root() == "" and pipe._skill_pathspec() == "*SKILL.md"
