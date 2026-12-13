"""R26: harvest passing episodes into the teacher index after each eval job."""
from __future__ import annotations

import json
from pathlib import Path


from beagle.benchmarks.osworld_v2 import harvest as hv
from beagle.benchmarks.osworld_v2.edit_lint import render_skill_teacher_block, select_skill_teachers

APPS = {"045": ["chrome"], "072": ["chrome"], "043": ["chrome", "calendar"], "001": ["calendar"]}


def _episode(native: Path, sample: str, score: float | None, *, shots: int = 1) -> Path:
    directory = native / "pyautogui" / "screenshot" / "m" / "tasks" / sample
    directory.mkdir(parents=True)
    if score is not None:
        (directory / "result.txt").write_text(f"{score}\n")
    (directory / "traj.jsonl").write_text(json.dumps({
        "step_num": 1, "action": {"action_type": "click", "x": 1, "y": 2}, "response": "open the menu",
    }) + "\n")
    (directory / "eval.log").write_text("GRADER LOG\n")
    (directory / "result.json").write_text("{}\n")
    for n in range(shots):
        (directory / f"step_{n + 1}_x.png").write_bytes(b"png")
    return directory


def _run(tmp_path: Path, name: str = "run1") -> Path:
    run = tmp_path / name
    native = run / "native"
    native.mkdir(parents=True)
    (native / "evolvee_checkout.txt").write_text(f"/e/vanilla.git@abc HEAD={'c' * 40}\n")
    _episode(native, "045__s0", 1.0)
    _episode(native, "045__s1", 0.0)
    _episode(native, "072__s2", 0.875)
    _episode(native, "043__s0", 1.0, shots=0)
    _episode(native, "001__s3", None)            # still running: no result.txt
    return native


def _harvest(native, index, **kw):
    return hv.harvest(native, index=index, apps_of=lambda t: APPS.get(t, []),
                      instruction_of=lambda t: f"Do task {t}\twith\nlines", today="2026-11-23", **kw)


def test_passing_episodes_are_appended_with_their_fields(tmp_path) -> None:
    native = _run(tmp_path)
    index = tmp_path / "teacher_index" / hv.HARVEST_NAME
    rows = _harvest(native, index)
    assert [(r["task"], r["sample"]) for r in rows] == [("043", "043__s0"), ("045", "045__s0")]
    row = {r["sample"]: r for r in hv.read_index(index)}["045__s0"]
    assert row == {
        "task": "045", "related_apps": "chrome", "run_dir": str(native.parent), "sample": "045__s0",
        "score": "1", "evolvee_sha": "c" * 40, "date": "2026-11-23",
        "traj": str(native / "pyautogui/screenshot/m/tasks/045__s0/traj.jsonl"),
        "instruction": "Do task 045 with lines",
        "screenshots": str(native / "pyautogui/screenshot/m/tasks/045__s0/step_*.png"),
    }
    assert {r["sample"]: r for r in hv.read_index(index)}["043__s0"]["related_apps"] == "chrome,calendar"
    assert index.read_text().splitlines()[0] == "\t".join(hv.COLUMNS)


def test_dedup_on_task_run_and_sample(tmp_path) -> None:
    native = _run(tmp_path)
    index = tmp_path / hv.HARVEST_NAME
    assert len(_harvest(native, index)) == 2
    assert _harvest(native, index) == []
    other = _run(tmp_path, "run2")                # same samples, another run: new rows
    assert len(_harvest(other, index)) == 2
    keys = [(r["task"], r["run_dir"], r["sample"]) for r in hv.read_index(index)]
    assert len(keys) == len(set(keys)) == 4


def test_eval_log_and_result_json_never_appear(tmp_path) -> None:
    native = _run(tmp_path)
    index = tmp_path / hv.HARVEST_NAME
    _harvest(native, index)
    text = index.read_text()
    assert "eval.log" not in text and "result.json" not in text and "GRADER" not in text


def test_harvested_rows_feed_select_skill_teachers_with_use_time_exclusion(tmp_path) -> None:
    native = _run(tmp_path)
    index = tmp_path / hv.HARVEST_NAME
    _harvest(native, index)
    rows = hv.harvest_rows(index)
    assert {(r[0], r[1]) for r in rows} == {("045", "harvest"), ("043", "harvest")}
    import beagle.benchmarks.osworld_v2.edit_lint as el
    original = el.related_apps
    el.related_apps = lambda task, root=None: APPS.get(task, [])
    try:
        # One teacher per shared app; the claimed task itself is never one.
        assert [c[0] for c in select_skill_teachers(["001"], rows)] == ["043"]      # calendar
        assert [c[0] for c in select_skill_teachers(["043"], rows)] == ["045"]      # 043 claimed
        assert select_skill_teachers(["043", "045"], rows) == []
        text, ids = render_skill_teacher_block(["043"], rows, instructions={"045": "Do task 045"})
        assert ids == ["045"] and "#### teacher harvest task 045" in text and "open the menu" in text
    finally:
        el.related_apps = original


def test_corpus_rows_include_the_harvest_beside_the_index(tmp_path) -> None:
    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    from evolve import teacher_supervision as ts
    corpus = tmp_path / "index.tsv"
    corpus.write_text("task\tharness\tscore\ttrace_path\tmemory_hit\tmemory_provenance\n"
                      "001\tv21\t1.0\t/t/001/trace.md\t\t\n")
    _harvest(_run(tmp_path), tmp_path / hv.HARVEST_NAME)
    # Merged code: core loads the curated index (load_corpus); the plugin's teacher hook adds the
    # harvest beside it (hooks.teacher_rows), as osworld-v2's corpus_rows did.
    from beagle.benchmarks.osworld_v2.hooks import teacher_rows
    rows = teacher_rows(ts.load_corpus(corpus), corpus)
    assert [r[0] for r in rows] == ["001", "043", "045"]
    assert rows[1][1] == "harvest"


def test_every_eval_job_harvests_through_the_harness(tmp_path, monkeypatch) -> None:
    import beagle.benchmarks.osworld_v2 as osw
    native = _run(tmp_path)
    index = tmp_path / hv.HARVEST_NAME
    monkeypatch.setattr(osw, "_OPTIONS", {"teacher_harvest": str(index)})
    import beagle.benchmarks.osworld_v2.edit_lint as el
    monkeypatch.setattr(el, "related_apps", lambda task, root=None: APPS.get(task, []))
    monkeypatch.setattr(el, "_task_instruction", lambda task, root=None: f"Do task {task}")
    assert osw.harvest_teachers(native, native.parent) == 2
    monkeypatch.setattr(osw, "_OPTIONS", {"teacher_harvest": "off"})
    assert osw.harvest_teachers(native, native.parent) == 0
    init = Path(osw.__file__).read_text(encoding="utf-8")
    assert init.index("harvest_teachers(native, Path(run_dir))") < init.index("result = _outcome(task, native)")


def test_manual_command_over_a_v21_arm(tmp_path, monkeypatch, capsys) -> None:
    arm = tmp_path / "v21_arm"
    _episode(arm / "results", "045", 1.0)
    import beagle.benchmarks.osworld_v2.edit_lint as el
    monkeypatch.setattr(el, "related_apps", lambda task, root=None: APPS.get(task, []))
    monkeypatch.setattr(el, "_task_instruction", lambda task, root=None: "")
    index = tmp_path / "out.tsv"
    assert hv.main([str(arm), "--index", str(index)]) == 0
    assert "harvested 1 passing episode(s)" in capsys.readouterr().out
    assert [r["task"] for r in hv.read_index(index)] == ["045"]
