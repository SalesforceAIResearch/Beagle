"""R18 (final_keep_rule: claimed): claimed pass counts come from the final job's own samples,
not round(rate * confirm-k). The knob says 3, the job ran k=5; the log follows the k=5 counts.
Under task_mean the pass counts are reporting only; the claimed means decide."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from tests.unit import task_mean_support as s

pipeline = s.pipeline
JOB_K = 5


def _result_k5(rates: dict[str, float], job_dir: Path):
    return s.result(rates, job_dir, counts_k=JOB_K)


def _pipe(claimed):
    return s.pipe(claimed)


def test_two_of_five_vs_one_of_five_is_done(tmp_path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO):
        out = s.finalize(tmp_path, monkeypatch, child={"X": 0.4, "Y": 0.0, "C1": 1.0},
                         parent={"X": 0.2, "Y": 0.0, "C1": 1.0}, mini={}, parent_score=0.4,
                         counts_k=JOB_K)
    assert out["status"] == "done"
    line = [r.getMessage() for r in caplog.records if "claimed passes" in r.getMessage()][-1]
    assert "child k=5, parent k=5" in line and "child 2/10 parent 1/10" in line


def test_one_of_five_twice_vs_two_of_five_is_no_change(tmp_path, monkeypatch) -> None:
    out = s.finalize(tmp_path, monkeypatch, child={"X": 0.2, "Y": 0.2, "C1": 1.0},
                     parent={"X": 0.4, "Y": 0.0, "C1": 1.0}, mini={}, parent_score=0.4,
                     counts_k=JOB_K)
    assert out["status"] == "no_change"


def test_parent_uses_its_own_stored_counts(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "3")
    final = _result_k5({"X": 0.4, "Y": 0.0}, tmp_path)
    parent = SimpleNamespace(task_rewards={"X": 0.5, "Y": 0.0}, subset_label="full@avg6",
                             metadata_json='{"task_passes": {"X": [3, 6], "Y": [0, 6]}, "k": 6}')
    with caplog.at_level(logging.INFO):
        _pipe(["X", "Y"])._claimed_passes_improved(final=final, parent_eval=parent, parent_solved=[])
    assert "child 2/10 parent 3/12" in caplog.text
    caplog.clear()
    parent = SimpleNamespace(task_rewards={"X": 0.2, "Y": 0.0}, subset_label="full@avg6", metadata_json="{}")
    with caplog.at_level(logging.INFO):
        _pipe(["X", "Y"])._claimed_passes_improved(final=final, parent_eval=parent, parent_solved=[])
    assert "parent k=6" in caplog.text and "parent 1/12" in caplog.text      # round(0.2 * 6)


def test_eval_k_sources() -> None:
    assert pipeline._eval_k({"a": (1, 5)}, {"k": 3}, "full@avg3") == 5
    assert pipeline._eval_k({}, {"k": 4}, "full@avg3") == 4
    assert pipeline._eval_k({}, {}, "full@avg3") == 3
    assert pipeline._eval_k({}, {}, "full") is None


def test_per_trial_rows_are_counted() -> None:
    rewards = {"043": [1.0, 0.875, 1.0, 0.0, 1.0], "072": [1.0, 0.0, 0.0, 1.0, 0.0]}
    rows = [{"task_id": t, "reward": r, "resolved": r >= 1.0} for t, rs in rewards.items() for r in rs]
    assert pipeline._task_pass_counts({"per_task_results": rows}) == {"043": (3, 5), "072": (2, 5)}
    assert pipeline._task_pass_counts({"per_task_results": [{"task_id": "043", "reward": 0.6}]}) == {}


def test_sample_scores_hook_gives_the_true_k(tmp_path, monkeypatch, caplog) -> None:
    """(a) first: the knob says 3, the rows say nothing (one row per task, label @avg3), but the
    job's sample_scores hook has 5 samples per task -> counts over 5, child and parent."""
    monkeypatch.setenv("DARWINX_GATE_CONFIRM_K_SAMPLES", "3")
    final = s.result({"X": 0.4, "Y": 0.0}, tmp_path / "job")       # one row per task, no counts
    final.subset = "full@avg3"
    final.raw = {**(final.raw or {}), "_avg_at_k": 3}
    parent_job = tmp_path / "pjob"
    parent_job.mkdir()

    class FiveSamples(s.FakeHooks):
        def sample_scores(self, job_dir):
            if Path(job_dir) == parent_job:
                return {"X": [1.0, 0.0, 0.0, 0.0, 0.0], "Y": [0.0] * 5}
            return {"X": [1.0, 0.0, 1.0, 0.0, 0.0], "Y": [0.0, 0.0, 0.0, 0.0, 1.0]}

    pipe = _pipe(["X", "Y"])
    pipe._hooks = FiveSamples()
    parent = SimpleNamespace(task_rewards={"X": 0.2, "Y": 0.0}, subset_label="full@avg3",
                             metadata_json="{}", job_log_path=str(parent_job))
    with caplog.at_level(logging.INFO):
        pipe._claimed_passes_improved(final=final, parent_eval=parent, parent_solved=[])
    line = [r.getMessage() for r in caplog.records if "claimed passes" in r.getMessage()][-1]
    assert "child k=5, parent k=5" in line and "child 3/10 parent 1/10" in line
