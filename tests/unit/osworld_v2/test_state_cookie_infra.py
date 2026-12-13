"""R61: a missing state cookie at grading is infra (never a 0); the runner stamps the
per-sample cache dir at episode start."""
from __future__ import annotations

import json
from pathlib import Path

from beagle.benchmarks import osworld_v2 as bench
from beagle.benchmarks.osworld_v2 import episode_infra as ei
from beagle.benchmarks.osworld_v2 import zero_table as zt
from beagle.types import Task
from tests.unit.osworld_v2.test_agent_crash import _quiet

COOKIE = ("[2026-11-24 04:12:10,613 ERROR state/38-EnvProcess-1] [GET_STATE_WITH_COOKIE] Cookie file "
          "not found: /x/cache/068__s0/state_cookie.json\n")


def _episode(root: Path, sample: str, log: str, score: str = "0.0") -> Path:
    d = root / "native" / "a" / "tasks" / sample
    d.mkdir(parents=True)
    (d / "result.txt").write_text(score + "\n")
    (d / "eval.log").write_text("start\n" + log + "Result: 0.00\n")
    return d


def test_a_missing_state_cookie_voids_the_score_as_infra(tmp_path, monkeypatch) -> None:
    hit = _episode(tmp_path, "068__s0", COOKIE)
    ok = _episode(tmp_path, "068__s1", "Returning state JSON directly\n", score="1.0")
    assert ei.void_eval_log_infra(tmp_path / "native") == {"068__s0": "state-cookie-missing"}
    assert not (hit / "result.txt").exists() and (hit / "result.txt.void").read_text() == "0.0\n"
    assert json.loads((hit / "infra.json").read_text())["kind"] == "state-cookie-missing"
    assert (ok / "result.txt").exists() and not (ok / "infra.json").exists()
    _quiet(monkeypatch)
    result = bench._outcome(Task(task_id="068__s0", problem_statement="x", benchmark="osworld-v2"),
                            tmp_path / "native")
    assert result.reward is None and result.error.startswith("INFRA: state-cookie-missing")
    from beagle.benchmarks.osworld_v2 import scores        # osworld-v2: gate_units.scores_from_job
    assert scores.scores_from_job(tmp_path / "native") == {"068": [1.0]}        # the 0 is not counted
    assert ei.void_eval_log_infra(tmp_path / "native") == {}                      # idempotent


def test_the_zero_table_names_the_pattern_on_an_unvoided_job(tmp_path) -> None:
    _episode(tmp_path, "068__s0", COOKIE)
    rows = zt.rows(tmp_path, parent_mean_of=lambda t: 1.0, tasks=["068"])
    assert rows[0]["verdict"] == "infra: state-cookie-missing"


def test_the_rollout_voids_after_the_run_and_the_runner_stamps_the_cache_dir() -> None:
    root = Path(bench.__file__).parent
    assert "void_eval_log_infra(native).items():      # R61" in (root / "__init__.py").read_text()
    runner = (root / "runner.py").read_text()
    body = runner[runner.index("    def _set_task_info"):]
    body = body[:body.index("\n\n\n")]
    assert "os.utime(self.cache_dir, None)" in body
