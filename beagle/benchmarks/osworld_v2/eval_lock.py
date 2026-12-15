"""When a second beagle process may start.

An evaluate may start beside an evolve, or beside another evaluate, when the
run directories differ and the sum of configured num_envs is at most config_env_cap()
(``options.vm_cap``, default 16, minus the kept instance = 15; R41).

An evolve may start beside another evolve, or beside an evaluate, when the
run directories differ, the state.db paths differ, and the num_envs sum is at
most config_env_cap() (15 by default). Claimed tasks must be disjoint when both evolves use the same evolvee
repo. The same run directory, a shared state.db, overlapping claimed tasks on
one evolvee repo, an unknown kind, or an unknown run directory still blocks.
"""

from __future__ import annotations


from pathlib import Path

DEFAULT_VM_CAP = 16
#: Guests outside any beagle config that count against the cap (one long-lived guest
#: kept for interactive debugging; R31/R41).
KEPT_INSTANCES = 1


def campaign_facts(data: dict) -> tuple[str, str, tuple[str, ...] | None, str]:
    """Run directory, state.db path, claimed task ids, and evolvee repo.

    state.db is ``<reports_root>/self_evolve/<run name>/state.db``. The evolve
    command sets the campaign name to the run name and the reports root to the
    run directory unless the config sets ``reports_root``. Claimed tasks are
    ``data[0].options.priority_tasks``.
    """
    run = data.get("run") or {}
    if not isinstance(run, dict):
        run = {}
    base = Path(str(run.get("dir") or ""))
    name = str(run.get("name") or "")
    if name:
        base = base / name
    run_dir = str(base)
    hparams = (data.get("algorithm") or {}).get("hparams") or {}
    if not isinstance(hparams, dict):
        hparams = {}
    reports = str(hparams.get("reports_root") or run_dir)
    if not name:
        db = ""
    else:
        db = str(Path(reports) / "self_evolve" / name / "state.db")
    rows = data.get("data") or []
    block = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    options = block.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    raw = options.get("priority_tasks")
    if not isinstance(raw, list):
        claimed: tuple[str, ...] | None = None
    else:
        claimed = tuple(str(item) for item in raw)
    role = data.get("evolvee") or data.get("agent") or {}
    source = ((role.get("harness") or {}).get("source") or {})
    repo = str(source.get("repo") or "")
    return run_dir, db, claimed, repo


def refusal(
    our_mode: str,
    our_dir: str,
    other_kind: str,
    other_dir: str | None,
    *,
    our_db: str | None = None,
    other_db: str | None = None,
    our_claimed: tuple[str, ...] | None = None,
    other_claimed: tuple[str, ...] | None = None,
    our_repo: str | None = None,
    other_repo: str | None = None,
) -> str | None:
    """The refusal sentence, or None when this neighbor may run beside us."""
    if our_mode != "evolve":
        if other_kind not in {"evaluate", "evolve"}:
            return "unknown process kind"
        if not our_dir or not other_dir:
            return "run dir unknown"
        if Path(our_dir).resolve() == Path(other_dir).resolve():
            return f"same run dir {our_dir}"
        return None
    if other_kind == "evaluate":
        if not our_dir or not other_dir:
            return "run dir unknown"
        if Path(our_dir).resolve() == Path(other_dir).resolve():
            return f"same run dir {our_dir}"
        return None
    if other_kind != "evolve":
        return "unknown process kind"
    if not our_dir or not other_dir:
        return "run dir unknown"
    if Path(our_dir).resolve() == Path(other_dir).resolve():
        return f"same run dir {our_dir}"
    if not our_db or not other_db:
        return "state.db path unknown"
    if Path(our_db).resolve() == Path(other_db).resolve():
        return f"same state.db {our_db}"
    if our_claimed is None or other_claimed is None:
        return "claimed tasks missing"
    overlap = sorted(set(our_claimed) & set(other_claimed))
    if overlap and not _different_evolvee(our_repo, other_repo):
        return "claimed tasks overlap: " + " ".join(overlap)
    return None


def _different_evolvee(our_repo: str | None, other_repo: str | None) -> bool:
    """True only when both configs name an evolvee repo and the paths differ."""
    if not our_repo or not other_repo:
        return False
    return Path(our_repo).resolve() != Path(other_repo).resolve()


def blocks(
    our_mode: str,
    our_dir: str,
    other_kind: str,
    other_dir: str | None,
    *,
    our_db: str | None = None,
    other_db: str | None = None,
    our_claimed: tuple[str, ...] | None = None,
    other_claimed: tuple[str, ...] | None = None,
    our_repo: str | None = None,
    other_repo: str | None = None,
) -> bool:
    """True when this neighbor forbids the launch before the env-count cap."""
    return (
        refusal(
            our_mode,
            our_dir,
            other_kind,
            other_dir,
            our_db=our_db,
            other_db=other_db,
            our_claimed=our_claimed,
            other_claimed=other_claimed,
            our_repo=our_repo,
            other_repo=other_repo,
        )
        is not None
    )


def env_sum(our_envs: int, running_envs: list[int]) -> int:
    return our_envs + sum(running_envs)


def vm_cap(configured=None) -> int:
    """Guest cap: the benchmark's ``options.vm_cap`` when given, otherwise 16."""
    raw = str(configured if configured is not None else "").strip()
    if not raw:
        return DEFAULT_VM_CAP
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_VM_CAP
    if value < 1:
        return DEFAULT_VM_CAP
    return value


def config_env_cap(configured=None) -> int:
    """R41: the num_envs beagle configs may use in total, and one eval at most: the guest cap
    (``options.vm_cap``) minus the kept instance(s). The launcher's sum check and the osworld-v2
    harness share it."""
    return max(1, vm_cap(configured) - KEPT_INSTANCES)


def over_cap(our_envs: int, running_envs: list[int], cap: int | None = None) -> bool:
    if cap is None:
        cap = config_env_cap()
    return env_sum(our_envs, running_envs) > cap


def argv_num_envs(args: list[str]) -> int | None:
    """``--num_envs N`` from a process command line, if it is present."""
    for index, arg in enumerate(args):
        if arg == "--num_envs" and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return None
        if arg.startswith("--num_envs="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                return None
    return None


def held_count(text: str, pids: set[int]) -> int | None:
    """Guest count from the Held section for one of ``pids``.

    A line names the count, then ``pid``, and sometimes ``script pid``.
    Only the Held section is read.
    """
    import re

    parts = text.split("## Held", 1)
    if len(parts) < 2:
        return None
    body = parts[1].split("\n## ", 1)[0]
    pattern = re.compile(
        r":\s*(\d+)\s*,\s*pid\s+(\d+)(?:\s*,\s*script pid\s+(\d+))?"
    )
    for line in body.splitlines():
        match = pattern.search(line)
        if match is None:
            continue
        named = {int(match.group(2))}
        if match.group(3):
            named.add(int(match.group(3)))
        if named & pids:
            return int(match.group(1))
    return None


def is_runner_argv(args: list[str]) -> bool:
    """True for a python beagle evaluate/evolve or run_multienv_claude.py process.

    Both launch forms count: the console script (``.venv/bin/beagle evolve``) and the
    pinned form (``<pin>/.venv/bin/python -m beagle.cli evolve``, launch_evolve.sh --pin).
    A shell whose argv merely contains those words is not a runner.
    """
    if not args:
        return False
    exe = Path(args[0]).name
    if exe in {"bash", "sh", "dash", "zsh", "ksh", "fish"} or exe.endswith(".sh"):
        return False
    if exe != "python" and not exe.startswith("python3") and not exe.startswith("python2"):
        return False
    for index, arg in enumerate(args):
        name = Path(arg).name
        if name == "run_multienv_claude.py":
            return True
        if name == "beagle" and index + 1 < len(args) and args[index + 1] in {"evaluate", "evolve"}:
            return True
        if module_run_kind(args, index) is not None:
            return True
    return False


def module_run_kind(args: list[str], index: int) -> str | None:
    """``evolve``/``evaluate`` when ``args[index:]`` is ``-m beagle.cli <kind>``, else None."""
    if args[index] != "-m" or index + 2 >= len(args):
        return None
    if args[index + 1] not in {"beagle.cli", "beagle"}:
        return None
    kind = args[index + 2]
    return kind if kind in {"evaluate", "evolve"} else None
