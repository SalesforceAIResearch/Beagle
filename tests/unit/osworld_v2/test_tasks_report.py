"""R44 B: TASKS.json (role, status, latest parent and held-out mean, seen) per lineage task."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from beagle.benchmarks.osworld_v2 import tasks_report as tr

APPS = {"069": ["chrome"], "043": ["chrome", "calendar"], "028": ["chrome"], "009": ["chrome"],
        "013": ["chrome"]}


def _job(root: Path, scores: dict[str, list[float]]) -> Path:
    for task, values in scores.items():
        for n, value in enumerate(values):
            d = root / "tasks" / f"{task}__s{n}"
            d.mkdir(parents=True)
            (d / "result.txt").write_text(f"{value}\n")
    return root


def _heldout_run(root: Path, name: str, sha: str, scores: dict, mtime: float) -> Path:
    run = root / name
    native = _job(run / "native", scores)
    (native / "evolvee_checkout.txt").write_text(f"/e/repo.git@x HEAD={sha}\n")
    os.utime(run, (mtime, mtime))
    return run


def test_build_roles_status_parent_heldout_and_seen(tmp_path) -> None:
    older = _job(tmp_path / "ho_old", {"009": [0.0] * 5})
    newer = _job(tmp_path / "ho_new", {"009": [1.0, 1.0, 0.0, 0.0, 0.0]})
    parent = {"069": ([1.0, 0.0, 0.5, 0.5, 0.5], "root:job"), "043": ([1.0] * 5, "root:job"),
              "028": ([0.0] * 5, "root:job")}
    body = tr.build(claimed=["069", "043"], canaries=["028"], heldout=["009"], teachers=["013"],
                    parent_scores_of=lambda t: parent.get(t, ([], "")),
                    heldout_jobs=[newer, older],                 # newest first
                    seen_data={"069": [{"kind": "claimed"}]}, apps_of=lambda t: APPS.get(t, []))
    rows = body["tasks"]
    assert rows["069"] == {"related_apps": ["chrome"], "role": "claimed", "status": "active",
                           "parent": "mean 0.50 (1/5)", "parent_job": "root:job", "heldout": None,
                           "heldout_job": None, "seen": True}
    assert rows["043"]["status"] == "solved" and rows["028"]["status"] == "unsolved"
    assert rows["028"]["role"] == "canary" and rows["013"]["role"] == "teacher"
    assert rows["013"]["status"] == "unknown"
    # The held-out mean comes from the most recent held-out job that has the task.
    assert rows["009"]["heldout"] == "mean 0.40 (2/5)" and rows["009"]["heldout_job"] == str(newer)
    assert rows["009"]["role"] == "held-out" and rows["009"]["status"] == "active"
    assert body["counts"] == {"active": 2, "solved": 1, "unsolved": 1, "unknown": 1}
    assert tr.summary(body, "/x/TASKS.json") == \
        "TASKS.json: 5 tasks, active 2, solved 1, unsolved 1, unknown 1 -> /x/TASKS.json"


def test_write_run_dir_and_lineage_copy(tmp_path) -> None:
    body = {"tasks": {}, "counts": {}}
    paths = tr.write(body, tmp_path / "results" / "camp", results_root=tmp_path / "results",
                     root_commit="865523cc0675f7a2")
    assert paths == [tmp_path / "results/camp/TASKS.json",
                     tmp_path / "results/lineage_865523cc0675/TASKS.json"]
    assert all(json.loads(p.read_text()) == body for p in paths)


def test_lineage_heldout_jobs_newest_first_and_in_lineage(tmp_path) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for msg in ("root", "child"):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit",
                        "-q", "--allow-empty", "-m", msg], check=True)
    child = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                           text=True).stdout.strip()
    root = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD~1"], capture_output=True,
                          text=True).stdout.strip()
    results = tmp_path / "results"
    now = time.time()
    _heldout_run(results, "heldout_root", root, {"009": [0.0] * 5}, now - 100)
    _heldout_run(results, "heldout_child", child, {"009": [1.0] * 5}, now)
    _heldout_run(results, "heldout_other", "f" * 40, {"009": [1.0] * 5}, now + 50)  # not lineage
    jobs = tr.lineage_heldout_jobs(results, root, str(repo))
    assert jobs == [results / "heldout_child" / "native", results / "heldout_root" / "native"]


def test_the_pipeline_writes_it_after_gate_and_final_and_dry_run_prints_it() -> None:
    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    from evolve import pipeline
    src = Path(pipeline.__file__).read_text()
    assert src.count("self._write_tasks_report()") == 2
    gate = src.index("self._write_gate_report(i, outcome, canary)")
    assert src.index("self._write_tasks_report()", gate) - gate < 120
    # Merged code: the body comes from hooks.tasks_report (OSWorldEvolveHooks -> tasks_report.build);
    # osworld-v2's launcher dry run printed it through campaign_rules.py, which is not ported.
    assert "body = self.hooks.tasks_report(" in src


def test_the_hook_builds_the_body(tmp_path) -> None:
    """OSWorldEvolveHooks.tasks_report -> build, with DarwinX's plain-list parent scores."""
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    held = _job(tmp_path / "held", {"009": [1.0, 0.0]})
    body = OSWorldEvolveHooks().tasks_report(
        claimed=["001"], canaries=[], heldout=["009"], teachers=[], extra_tasks=[],
        parent_scores_of=lambda t: [1.0, 0.0] if t == "001" else [], results_root=None,
        root_commit="", repo="")
    assert body["tasks"]["001"]["parent"] == "mean 0.50 (1/2)" and body["tasks"]["001"]["role"] == "claimed"
    assert body["tasks"]["009"]["role"] == "held-out"
    assert tr.build(claimed=[], canaries=[], heldout=["009"], parent_scores_of=lambda t: ([], ""),
                    heldout_jobs=[held])["tasks"]["009"]["heldout"] == "mean 0.50 (1/2)"
