"""R26/R47 (ported, core part): with ``teacher_corpus`` set, the analyze prompt gets passing
episodes of other tasks from the teacher index, rendered by ``hooks.proposer_traces("teacher")``.

DarwinX reads the index (``teacher_supervision.load_corpus``) and passes the claimed tasks, the
excluded ones (held-out, pending, canaries, ``teacher_exclude``) and ``self_only``
(``teacher_sources``); the benchmark picks and renders. A failure rejects the iteration. MAIN's
env-gated ``maybe_teacher_block`` does not read the corpus. The harvest itself (osworld-v2's
``harvest.py``) is benchmark plugin code, not ported here. Rewritten against fake hooks.
"""
from __future__ import annotations

from types import SimpleNamespace

from beagle.algorithms.darwinx.vendor.evolve import teacher_supervision as ts
from tests.unit import task_mean_support as tm

HEADER = "task\tharness\tscore\ttrace_path\tmemory_hit\tmemory_provenance\n"


def _corpus(tmp_path, rows: list[str]):
    path = tmp_path / "teacher_index" / "index.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(r + "\n" for r in rows))
    return path


def _pipe(tmp_path, **cfg):
    corpus = _corpus(tmp_path, ["045\tself\t1.0\t/t/045/trace.md\t\t", "043\tother\t1.0\t/t/043/trace.md\t\t",
                                "072\tself\t1.0\t/t/072/trace.md\t\t", "001\tself\t0.5\t/t/001/trace.md\t\t",
                                "009\tself\t1.0\t/t/009/trace.md\t\t"])
    p = tm.lineage_pipe(None, claimed=("072",), teacher_corpus=str(corpus), **cfg)
    p._hooks = tm.TraceHooks()
    return p


def test_load_corpus_reads_the_index(tmp_path) -> None:
    path = _corpus(tmp_path, ["001\tv\t1.0\t/t/001/trace.md\tyes\tself", "", "7\tw\t0.5\t/t/7.md"])
    assert ts.load_corpus(path) == [("001", "v", 1.0, ts.Path("/t/001/trace.md"), "yes", "self"),
                                    ("7", "w", 0.5, ts.Path("/t/7.md"), "", "")]
    assert ts.load_corpus(None) == [] and ts.load_corpus(tmp_path / "missing.tsv") == []


def test_the_hook_gets_the_rows_claimed_and_exclusions(tmp_path) -> None:
    p = _pipe(tmp_path, guard_canary_tasks=["009"], teacher_exclude=["043"])
    text = p._skill_teacher_block()
    (block, ctx), = p.hooks.calls
    assert block == "teacher" and ctx["claimed"] == ["072"] and ctx["self_only"] is True
    assert set(ctx["exclude"]) == {"009", "043"}
    assert [r[0] for r in ctx["rows"]] == ["045", "043", "072", "001", "009"]
    assert text == "### Same-app teacher episodes\n#### teacher self task 045 score 1.0\n"
    assert p._skill_teacher_tasks == ["045"]
    assert p._skill_teacher_files == [("045", ts.Path("/t/045/trace.md"))]
    rows = p._lineage_files().prompt_entries([], p._skill_teacher_files, node="n", pipeline="p")
    assert [(t, r["kind"]) for t, r in rows] == [("045", "teacher")]


def test_teacher_sources_all_lifts_self_only(tmp_path) -> None:
    p = _pipe(tmp_path, teacher_sources="all")
    assert "#### teacher other task 043" in p._skill_teacher_block()


def test_no_corpus_no_block(tmp_path) -> None:
    p = tm.lineage_pipe(None, claimed=("072",))
    p._hooks = tm.TraceHooks()
    assert p._skill_teacher_block() == "" and p.hooks.calls == []
    assert p._evidence_blocks() == ""


def test_a_failing_teacher_block_rejects_the_iteration(tmp_path) -> None:
    class Broken(tm.TraceHooks):
        def proposer_traces(self, block, **ctx):
            raise RuntimeError("index unreadable")

    p = _pipe(tmp_path)
    p._hooks = Broken()
    assert p._skill_teacher_block() == "" and p._teacher_block_failed
    written, persisted = {}, []
    p._write_stage = lambda name, body: written.__setitem__(name, body)
    p._persist_iteration_outcome = lambda outcome, **kw: persisted.append(kw)
    outcome = SimpleNamespace(reason=None)
    assert p._stop_for_teacher_block(1, outcome)
    assert outcome.reason == "teacher_block_failed"
    assert written["iter_1_decision.txt"] == "reject teacher_block_failed"
    assert persisted == [{"stage": "analyze", "outcome_name": "teacher_block_failed"}]


def test_maybe_teacher_block_does_not_read_the_corpus(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DARWINX_GATE_TEACHER_SUPERVISION", raising=False)
    _pipe(tmp_path)._skill_teacher_block()
    assert ts.maybe_teacher_block("045") == ""
