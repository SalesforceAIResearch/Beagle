"""Launch preflight for an OSWorld-V2 evolve or evaluate: ``python -m beagle.benchmarks.osworld_v2.preflight``.

Called by ``scripts/osworld_v2/launch_evolve.sh`` before anything starts; prints one line per
check and exits 1 at the first failure (its line is the last one). Nothing here starts a guest.

* hooks: the config's benchmark resolves :class:`~.hooks.OSWorldEvolveHooks` the way DarwinX does.
* options: the tree, its interpreter and the task list exist; the guest password variable named by
  ``options.client_password_env`` is set (its value is never printed); ``num_envs`` fits the cap.
* guests: ``num_envs`` plus every running beagle evolve/evaluate or OSWorld runner process's
  ``num_envs`` is at most ``config_env_cap(options.vm_cap)``; a neighbour on the same run dir, the
  same state.db or overlapping claimed tasks of the same evolvee refuses (``eval_lock.refusal``).
  A neighbour whose ``num_envs`` is not on its command line or in its config is read from the
  ``--vm-ledger`` file's Held section, else refuses.
* disk: free space under the run dir is at least 40 MB per episode still to run plus 3 GB.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

from beagle.benchmarks.osworld_v2 import eval_lock as el

EPISODE_BYTES = 40 * 1024 * 1024
RESERVE_BYTES = 3 * 1024 ** 3


class PreflightError(RuntimeError):
    pass


def _data_block(raw: dict) -> dict:
    rows = raw.get("data") or []
    block = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    if block.get("benchmark") != "osworld-v2":
        raise PreflightError(f"data[0].benchmark is {block.get('benchmark')!r}, not osworld-v2")
    return block


def check_hooks(raw: dict) -> str:
    from beagle.benchmarks import get
    from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
    block = _data_block(raw)
    hooks = get("osworld-v2").evolve_hooks({"name": "osworld-v2", "options": dict(block.get("options") or {})})
    if not isinstance(hooks, OSWorldEvolveHooks):
        raise PreflightError(f"osworld-v2 resolved {type(hooks).__name__}, not OSWorldEvolveHooks")
    return f"hooks: {type(hooks).__name__}"


def check_options(raw: dict) -> list[str]:
    options = dict(_data_block(raw).get("options") or {})
    out = []
    tree = Path(str(options.get("tree") or ""))
    if not str(options.get("tree") or "") or not tree.is_dir():
        raise PreflightError("options.tree is not a directory")
    python = Path(str(options.get("python") or ""))
    if not python.is_file():
        raise PreflightError("options.python is not a file")
    tasks = Path(str(options.get("tasks_file") or tree / "evaluation_examples" / "test_v2.json"))
    if not tasks.is_file():
        raise PreflightError("options.tasks_file is missing")
    name = str(options.get("client_password_env") or "").strip()
    if name and not os.environ.get(name):
        raise PreflightError(f"options.client_password_env names {name}, which is unset")
    envs = int(options.get("num_envs") or 0)
    cap = el.config_env_cap(options.get("vm_cap"))
    if envs < 1 or envs > cap:
        raise PreflightError(f"num_envs {envs} is outside 1..{cap} (options.vm_cap minus the kept guest)")
    out.append(f"options: tree, python, tasks_file present; num_envs {envs} of cap {cap}")
    return out


def _cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw if part]


def _ppid(pid: int) -> int:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return 0
    fields = raw[raw.rfind(")") + 2:].split()
    return int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else 0


def _ancestors(pid: int) -> set[int]:
    found: set[int] = set()
    while pid > 1 and pid not in found:
        found.add(pid)
        pid = _ppid(pid)
    return found


def _kind_and_config(pid: int, args: list[str]) -> tuple[str | None, dict | None]:
    kind = None
    for index, arg in enumerate(args):
        if Path(arg).name == "beagle" and index + 1 < len(args) and args[index + 1] in {"evolve", "evaluate"}:
            kind = args[index + 1]
        kind = kind or el.module_run_kind(args, index)
    if kind is None:
        return None, None
    path = None
    for index, arg in enumerate(args):
        if arg == "--config" and index + 1 < len(args):
            path = args[index + 1]
        elif arg.startswith("--config="):
            path = arg.split("=", 1)[1]
    if path is None:
        return kind, None
    full = Path(path) if Path(path).is_absolute() else Path(f"/proc/{pid}/cwd") / path
    try:
        data = yaml.safe_load(full.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return kind, None
    return kind, data if isinstance(data, dict) else None


def running_neighbours(*, our_pid: int, ledger_text: str = "") -> list[dict]:
    """Every beagle evolve/evaluate or OSWorld runner process tree on this host other than ours,
    counted once at its outermost runner process."""
    ours = _ancestors(our_pid)
    runners = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) not in ours:
            args = _cmdline(int(entry.name))
            if el.is_runner_argv(args):
                runners[int(entry.name)] = args
    out = []
    for pid, args in sorted(runners.items()):
        if any(parent in runners for parent in _ancestors(pid) - {pid}):
            continue                                    # counted at its outermost runner
        kind, data = _kind_and_config(pid, args)
        envs = None
        if data is not None:
            options = ((data.get("data") or [{}])[0] or {}).get("options") or {}
            envs = int(options["num_envs"]) if str(options.get("num_envs") or "").isdigit() else None
        if envs is None:
            envs = el.argv_num_envs(args)
        if envs is None:
            envs = el.held_count(ledger_text, _ancestors(pid))
        out.append({"pid": pid, "kind": kind or "runner", "config": data, "num_envs": envs})
    return out


def check_guests(raw: dict, mode: str, *, our_pid: int, ledger_text: str = "") -> list[str]:
    options = dict(_data_block(raw).get("options") or {})
    ours = int(options.get("num_envs") or 0)
    cap = el.config_env_cap(options.get("vm_cap"))
    run_dir, db, claimed, repo = el.campaign_facts(raw)
    lines, counted = [], []
    for other in running_neighbours(our_pid=our_pid, ledger_text=ledger_text):
        if other["num_envs"] is None:
            raise PreflightError(f"pid {other['pid']} ({other['kind']}): num_envs unknown "
                                 "(not on its command line, its config, or the --vm-ledger)")
        counted.append(other["num_envs"])
        if other["config"] is not None:
            o_dir, o_db, o_claimed, o_repo = el.campaign_facts(other["config"])
            why = el.refusal(mode, run_dir, other["kind"], o_dir, our_db=db, other_db=o_db,
                             our_claimed=claimed, other_claimed=o_claimed, our_repo=repo, other_repo=o_repo)
            if why:
                raise PreflightError(f"pid {other['pid']} ({other['kind']}): {why}")
        lines.append(f"neighbour pid {other['pid']} {other['kind']} num_envs {other['num_envs']}")
    if el.over_cap(ours, counted, cap):
        raise PreflightError(f"guests: {el.env_sum(ours, counted)} over the cap {cap}")
    lines.append(f"guests: {el.env_sum(ours, counted)} of cap {cap} "
                 f"({el.vm_cap(options.get('vm_cap'))} guests, {el.KEPT_INSTANCES} kept)")
    return lines


def check_disk(raw: dict, run_dir: Path) -> str:
    block = _data_block(raw)
    episodes = len(block.get("tasks") or []) * int(block.get("num_samples") or 1)
    native = run_dir / "native"
    done = sum(1 for _ in native.rglob("result.txt")) if native.is_dir() else 0
    need = max(0, episodes - done) * EPISODE_BYTES + RESERVE_BYTES
    probe = run_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < need:
        raise PreflightError(f"disk: {free // 2**20} MB free under the run dir, need {need // 2**20} MB")
    return f"disk: {free // 2**20} MB free, need {need // 2**20} MB ({max(0, episodes - done)} episodes to run)"


def run(config: str | Path, *, mode: str, vm_ledger: str | None = None, our_pid: int | None = None) -> int:
    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
    run_cfg = raw.get("run") or {}
    run_dir = Path(str(run_cfg.get("dir") or ".")) / str(run_cfg.get("name") or "run")
    ledger = Path(vm_ledger).read_text(encoding="utf-8") if vm_ledger else ""
    try:
        print(check_hooks(raw))
        for line in check_options(raw):
            print(line)
        for line in check_guests(raw, mode, our_pid=our_pid or os.getpid(), ledger_text=ledger):
            print(line)
        print(check_disk(raw, run_dir))
    except PreflightError as exc:
        print(f"preflight: {exc}")
        return 1
    print("preflight: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m beagle.benchmarks.osworld_v2.preflight",
                                 description="OSWorld-V2 launch preflight (no guest is started)")
    ap.add_argument("config")
    ap.add_argument("--mode", choices=("evolve", "evaluate"), default="evolve")
    ap.add_argument("--vm-ledger", default=None, help="a ledger file with a Held section (guest counts)")
    ap.add_argument("--launcher-pid", type=int, default=None, help="excluded from the neighbour scan")
    args = ap.parse_args(argv)
    return run(args.config, mode=args.mode, vm_ledger=args.vm_ledger, our_pid=args.launcher_pid)


if __name__ == "__main__":
    sys.exit(main())
