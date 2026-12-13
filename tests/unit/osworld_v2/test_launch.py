"""scripts/osworld_v2/launch_evolve.sh and its preflight (no guest is ever started here)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from beagle.benchmarks.osworld_v2 import preflight as pf

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "scripts" / "osworld_v2" / "launch_evolve.sh"


def _raw(tmp_path: Path, **options) -> dict:
    tree = tmp_path / "osw"
    (tree / "evaluation_examples").mkdir(parents=True, exist_ok=True)
    (tree / "evaluation_examples" / "test_v2.json").write_text('{"tasks": ["001"]}')
    python = tmp_path / "py"
    python.write_text("")
    opts = {"tree": str(tree), "python": str(python), "num_envs": 4, "priority_tasks": ["001"],
            **options}
    return {"run": {"dir": str(tmp_path / "results"), "name": "r1"},
            "evolvee": {"harness": {"source": {"repo": "/fx/evolvee.git"}}},
            "data": [{"benchmark": "osworld-v2", "tasks": ["001", "002"], "num_samples": 3,
                      "options": opts}]}


def test_hooks_check_names_the_plugin_hooks(tmp_path) -> None:
    assert pf.check_hooks(_raw(tmp_path)) == "hooks: OSWorldEvolveHooks"
    with pytest.raises(pf.PreflightError, match="not osworld-v2"):
        pf.check_hooks({"data": [{"benchmark": "other"}]})


def test_options_check(tmp_path, monkeypatch) -> None:
    assert "num_envs 4 of cap 15" in pf.check_options(_raw(tmp_path))[0]
    with pytest.raises(pf.PreflightError, match="outside 1..7"):
        pf.check_options(_raw(tmp_path, num_envs=8, vm_cap=8))
    monkeypatch.delenv("FX_GUEST_PW", raising=False)
    with pytest.raises(pf.PreflightError, match="FX_GUEST_PW, which is unset"):
        pf.check_options(_raw(tmp_path, client_password_env="FX_GUEST_PW"))
    monkeypatch.setenv("FX_GUEST_PW", "not-printed")
    assert "not-printed" not in " ".join(pf.check_options(_raw(tmp_path, client_password_env="FX_GUEST_PW")))
    raw = _raw(tmp_path)
    raw["data"][0]["options"]["tree"] = str(tmp_path / "missing")
    with pytest.raises(pf.PreflightError, match="options.tree"):
        pf.check_options(raw)


def _neighbour(tmp_path, *, envs, run_name="other", tasks=("009",), repo="/fx/evolvee.git", kind="evolve"):
    raw = _raw(tmp_path)
    raw["run"]["name"] = run_name
    raw["evolvee"]["harness"]["source"]["repo"] = repo
    raw["data"][0]["options"].update(num_envs=envs, priority_tasks=list(tasks))
    return {"pid": 4242, "kind": kind, "config": raw, "num_envs": envs}


def test_guest_check_sums_neighbours_against_the_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pf, "running_neighbours", lambda **k: [_neighbour(tmp_path, envs=8)])
    lines = pf.check_guests(_raw(tmp_path), "evolve", our_pid=1)
    assert lines[-1].startswith("guests: 12 of cap 15")
    monkeypatch.setattr(pf, "running_neighbours", lambda **k: [_neighbour(tmp_path, envs=12)])
    with pytest.raises(pf.PreflightError, match="16 over the cap 15"):
        pf.check_guests(_raw(tmp_path), "evolve", our_pid=1)


@pytest.mark.parametrize("other,why", [
    (dict(run_name="r1"), "same run dir"),
    (dict(tasks=("001",)), "claimed tasks overlap: 001"),
])
def test_guest_check_refuses_a_conflicting_neighbour(tmp_path, monkeypatch, other, why) -> None:
    monkeypatch.setattr(pf, "running_neighbours", lambda **k: [_neighbour(tmp_path, envs=1, **other)])
    with pytest.raises(pf.PreflightError, match=why):
        pf.check_guests(_raw(tmp_path), "evolve", our_pid=1)


def test_guest_check_refuses_an_uncounted_neighbour(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pf, "running_neighbours",
                        lambda **k: [{"pid": 7, "kind": "runner", "config": None, "num_envs": None}])
    with pytest.raises(pf.PreflightError, match="num_envs unknown"):
        pf.check_guests(_raw(tmp_path), "evolve", our_pid=1)


def test_neighbour_scan_never_counts_this_process(tmp_path) -> None:
    pids = {n["pid"] for n in pf.running_neighbours(our_pid=os.getpid())}
    assert os.getpid() not in pids


def test_disk_check(tmp_path, monkeypatch) -> None:
    raw = _raw(tmp_path)
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024 ** 3))
    assert "6 episodes to run" in pf.check_disk(raw, tmp_path / "results" / "r1")
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: SimpleNamespace(free=1024 ** 3))
    with pytest.raises(pf.PreflightError, match="disk:"):
        pf.check_disk(raw, tmp_path / "results" / "r1")


def test_run_prints_one_line_per_check_and_stops_at_the_first_failure(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(pf, "running_neighbours", lambda **k: [])
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: SimpleNamespace(free=100 * 1024 ** 3))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(_raw(tmp_path)))
    assert pf.run(cfg, mode="evolve", our_pid=1) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "hooks: OSWorldEvolveHooks" and out[-1] == "preflight: ok"
    cfg.write_text(yaml.safe_dump(_raw(tmp_path, num_envs=40)))
    assert pf.run(cfg, mode="evolve", our_pid=1) == 1
    assert capsys.readouterr().out.splitlines()[-1].startswith("preflight: num_envs 40")


def test_the_trainer_dry_run_names_the_resolved_hooks() -> None:
    from beagle.trainer import _evolve_hooks_label
    assert _evolve_hooks_label(SimpleNamespace(name="osworld-v2", options={})) == "OSWorldEvolveHooks"
    assert _evolve_hooks_label(SimpleNamespace(name="terminal_bench_2_1", options={})) == ""
    assert _evolve_hooks_label(SimpleNamespace(name="no-such", options={})).startswith("unresolved")


def _launch(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(LAUNCHER), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=60)


def test_launcher_syntax_and_usage() -> None:
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    got = _launch()
    assert got.returncode == 1 and "usage:" in got.stderr
    assert "unknown flag --nope" in _launch("x.yaml", "--nope").stderr


def test_launcher_refuses_an_env_file_others_can_read(tmp_path) -> None:
    env = tmp_path / "creds.env"
    env.write_text("FX_KEY=not-printed\n")
    env.chmod(0o644)
    got = _launch("examples/osworld_v2/evaluate.yaml", "--evaluate", "--env-file", str(env), "--dry-run")
    assert got.returncode == 1 and "has mode 644 (want 600)" in got.stderr
    assert "not-printed" not in got.stdout + got.stderr


def test_launcher_refuses_an_untracked_config(tmp_path) -> None:
    cfg = ROOT / "examples" / "osworld_v2" / "fx_untracked_test.yaml"
    try:
        cfg.write_text("run: {}\n")
        got = _launch(str(cfg), "--dry-run")
        assert got.returncode == 1 and "not tracked by git" in got.stderr
    finally:
        cfg.unlink(missing_ok=True)
    outside = tmp_path / "c.yaml"
    outside.write_text("run: {}\n")
    assert "must be inside" in _launch(str(outside), "--dry-run").stderr


def test_launcher_names_no_host_path() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for host in ("/home/", "OSWorld-V2-v21", "RELAY", "ami-"):
        assert host not in text


def _isolated_git_env(tmp_path: Path) -> dict:
    """An environment in which git can only see repositories under ``tmp_path``.

    Every inherited ``GIT_*`` variable is dropped: under ``git rebase --exec`` or a hook,
    ``GIT_DIR`` / ``GIT_WORK_TREE`` point at the enclosing repository, and a ``git init`` or
    ``git worktree add`` would then rewrite *that* repository's config instead of the scratch one.
    Global/system config is hidden too, and discovery stops at ``tmp_path``.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CEILING_DIRECTORIES=str(tmp_path), GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, HOME=str(tmp_path))
    return env


def _repo_git_state() -> tuple[bytes, list[str]] | None:
    """The enclosing repository's shared config bytes and worktree list (None outside a checkout)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    got = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         capture_output=True, text=True, env=env)
    if got.returncode != 0:
        return None
    common = Path(got.stdout.strip())
    worktrees = subprocess.run(["git", "-C", str(ROOT), "worktree", "list", "--porcelain"],
                               capture_output=True, text=True, env=env, check=True).stdout
    return (common / "config").read_bytes(), sorted(l for l in worktrees.splitlines() if l.startswith("worktree "))


def test_pin_re_runs_once_from_one_worktree(tmp_path) -> None:
    """--pin re-executes the launcher from <repo>/../beagle-runs/<sha12> exactly once; the pinned
    launcher recognises its own tree (no second pin inside the pin). Every git call is confined to
    ``tmp_path``: the repository this test lives in is never touched (its config bytes and worktree
    list are asserted unchanged)."""
    before = _repo_git_state()
    env = _isolated_git_env(tmp_path)
    repo = tmp_path / "repo"
    (repo / "scripts" / "osworld_v2").mkdir(parents=True)
    (repo / "scripts" / "osworld_v2" / "launch_evolve.sh").write_text(LAUNCHER.read_text())
    (repo / "c.yaml").write_text("run: {}\n")
    stub = tmp_path / "py"
    stub.write_text("#!/bin/sh\necho /nonexistent/beagle/__init__.py\n")
    stub.chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(repo)]
    try:
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env, cwd=tmp_path)
        gitdir = subprocess.run(git + ["rev-parse", "--absolute-git-dir"], check=True, env=env,
                                capture_output=True, text=True).stdout.strip()
        assert Path(gitdir) == repo / ".git"                           # the scratch repo, nothing else
        subprocess.run(git + ["add", "-A"], check=True, env=env)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True, env=env)
        got = subprocess.run(["bash", str(repo / "scripts/osworld_v2/launch_evolve.sh"), str(repo / "c.yaml"),
                              "--pin", "--dry-run", "--python", str(stub)], cwd=repo, capture_output=True,
                             text=True, timeout=60, env=env)
        assert got.stdout.count("pin: re-running from") == 1, got.stdout + got.stderr
        assert "beagle imports from outside" in got.stderr            # the stub, as intended
        pins = list((tmp_path / "beagle-runs").iterdir())
        assert len(pins) == 1 and not (pins[0] / "beagle-runs").exists()
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(pins[0])],
                       check=False, env=env)
    finally:
        assert _repo_git_state() == before, "the test touched the enclosing repository"
