"""R69 (closed display-only): the vm-connection signal is reported next to a score, never voids."""
from __future__ import annotations

from beagle.benchmarks.osworld_v2 import episode_infra as ei
from beagle.benchmarks.osworld_v2 import void_infra as vi
from beagle.benchmarks.osworld_v2 import zero_table as zt

SETUP = "[2026-11-24 01:00:00,1 ERROR setup/1114-EnvProcess-1] Attempt 1: Failed to connect, retrying. " \
        "Error: BrowserType.connect_over_cdp: socket hang up\n"
RUN = "[2026-11-24 01:05:00,1 ERROR python/684-EnvProcess-1] Failed to execute command.\n"
ABORT = "[2026-11-24 01:05:00,1 ERROR python/684-EnvProcess-1] ('Connection aborted.', RemoteDisconnected())\n"


def _ep(root, sample, log, score="0.0"):
    d = root / "camp" / "_evals" / "_iso" / "x" / "runs" / "r" / "native" / "a" / "tasks" / sample
    d.mkdir(parents=True)
    (d / "result.txt").write_text(score + "\n")
    (d / "eval.log").write_text(log)
    return d


def test_the_rule_needs_setup_then_a_run_failure(tmp_path) -> None:
    assert ei.display_signals(_ep(tmp_path, "028__s0", SETUP + RUN)) == ["vm-connection"]
    assert ei.display_signals(_ep(tmp_path, "028__s1", SETUP + ABORT)) == ["vm-connection"]
    assert ei.display_signals(_ep(tmp_path, "028__s2", SETUP)) == []              # recovered setup retry
    assert ei.display_signals(_ep(tmp_path, "028__s3", RUN + SETUP)) == []        # wrong order
    assert ei.display_signals(_ep(tmp_path, "028__s4", "INFO " + "BrowserType.connect_over_cdp\n" + RUN)) == []


def test_it_never_voids_and_the_scan_lists_it(tmp_path) -> None:
    d = _ep(tmp_path, "028__s0", SETUP + RUN)
    assert ei.eval_log_infra(d) is None
    assert ei.void_eval_log_infra(tmp_path / "camp" / "_evals" / "_iso" / "x" / "runs" / "r" / "native") == {}
    assert vi.scan(tmp_path, apply=True) == []
    assert (d / "result.txt").read_text() == "0.0\n" and not (d / "infra.json").exists()
    assert [(f.name, k, s) for f, k, s in vi.signal_scan(tmp_path)] == [("028__s0", "vm-connection", "0.0")]


def test_the_zero_table_shows_it_as_display_only(tmp_path) -> None:
    _ep(tmp_path, "028__s0", SETUP + RUN)
    rows = zt.rows(tmp_path / "camp", parent_mean_of=lambda t: 1.0, tasks=["028"])
    assert rows[0]["verdict"] == "unexplained zero" and rows[0]["signals"] == ["vm-connection"]
    assert zt.render(rows)[1].endswith("-> unexplained zero [vm-connection (display only)]")


def _jobdir(root, scores):
    for task, values in scores.items():
        for n, v in enumerate(values):
            d = root / "tasks" / f"{task}__s{n}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.txt").write_text(f"{v}\n")
    return root


def test_the_suspected_infra_line_names_the_signal(tmp_path) -> None:
    """Merged code: core R66 lists the benchmark's void-grade classify_infra hits under the line
    (none here) and names the display-only vm-connection signal inline, as osworld-v2 did."""
    import logging
    from types import SimpleNamespace

    from beagle.algorithms.darwinx._launch import prepare_import_path
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    prepare_import_path()
    from evolve import pipeline
    job = _jobdir(tmp_path / "job", {"068": [0.0, 0.0]})
    (job / "tasks" / "068__s1" / "eval.log").write_text(SETUP + RUN)
    pipe = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    pipe.log = logging.getLogger("r69")
    pipe._hooks = OSWorldEvolveHooks()
    pipe.cfg = SimpleNamespace(rerun_allzero_parent_min=0.8)
    pipe._run_mini_eval = lambda tasks, **kw: SimpleNamespace(job_dir=_jobdir(tmp_path / "rr", {"068": [0.0, 0.0]}))
    _replaced, lines = pipe._rerun_suspected_infra(job, ["068"], parent_mean_of=lambda t: 1.0, iteration=1,
                                                   suffix="_rerun_infra")
    assert "errors: 0" in lines[0]
    assert lines[0].endswith("zeros stand; display-only signals: 068__s1 vm-connection")
    assert lines[1] == "  none found"
