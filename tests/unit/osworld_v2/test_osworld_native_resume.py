"""--resume keeps a native result.txt and reruns a task that never got one."""

from __future__ import annotations

from beagle.benchmarks.osworld_v2 import OSWorldV2Harness
from beagle.rollout.resume import plan_resume
from beagle.types import Task, TaskContext


def _items(*ids: str):
    return [(Task(task_id=i, benchmark="osworld-v2"), TaskContext(image=None)) for i in ids]


def test_result_txt_is_kept_and_a_trace_without_one_is_rerun(tmp_path) -> None:
    done = tmp_path / "native" / "tasks" / "001"
    done.mkdir(parents=True)
    (done / "result.txt").write_text("1.0\n", encoding="utf-8")
    cut = tmp_path / "native" / "tasks" / "013"
    cut.mkdir(parents=True)
    (cut / "traj.jsonl").write_text("{", encoding="utf-8")

    items = _items("001", "013")
    prior = OSWorldV2Harness().completed(items, run_dir=tmp_path)
    assert [row.task_id for row in prior] == ["001"]
    assert prior[0].reward == 1.0
    assert prior[0].resolved is True

    plan = plan_resume(items, prior, resume=True)
    assert plan.rerun_ids == ["013"]
    assert set(plan.keep) == {"001"}


def test_a_failing_score_is_not_rerun(tmp_path) -> None:
    folder = tmp_path / "native" / "tasks" / "005"
    folder.mkdir(parents=True)
    (folder / "result.txt").write_text("0.0\n", encoding="utf-8")
    items = _items("005")
    prior = OSWorldV2Harness().completed(items, run_dir=tmp_path)
    assert prior[0].reward == 0.0
    assert prior[0].resolved is False
    assert prior[0].error is None
    plan = plan_resume(items, prior, resume=True)
    assert plan.rerun_ids == []
    assert set(plan.keep) == {"005"}


def test_unreadable_result_txt_is_not_treated_as_missing(tmp_path) -> None:
    folder = tmp_path / "native" / "tasks" / "006"
    folder.mkdir(parents=True)
    (folder / "result.txt").write_text("\n", encoding="utf-8")
    items = _items("006")
    prior = OSWorldV2Harness().completed(items, run_dir=tmp_path)
    assert prior[0].reward is None
    assert prior[0].error
    plan = plan_resume(items, prior, resume=True)
    assert plan.rerun_ids == []
