"""OSWorld-V2 on the frozen tree, driven by run_multienv_claude.py.

The native runner owns the guests. This harness only launches it and reads
result.txt. Paths, the agent selector, and the runner flags come from the
benchmark ``options`` in the evaluate config. No new environment variables.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace

from beagle.benchmarks.base import (
    Benchmark, BenchmarkHarness, BenchmarkSpec, Grader, TaskSource,
    GradeReport, read_result_json, write_result_json,
)
from beagle.benchmarks.grader import InBandGrader
from beagle.benchmarks.harness import NativeRunnerHarness
from beagle.benchmarks.registry import register
from beagle.benchmarks.source import TaskItem, select_and_sample
from beagle.rollout.runtime.protocol import ContainerRuntime
from beagle.types import RolloutStatus, Task, TaskContext, TaskResult, TrajectoryRef

_NAME = "osworld-v2"
# InBandGrader treats a reward as resolved when reward >= threshold. The next
# float above 0.99 makes that test equivalent to score > 0.99.
_PASS_THRESHOLD = math.nextafter(0.99, 2.0)
_OPTIONS: dict = {}

_REQUIRED = (
    "tree",
    "agent",
    "watcher",
    "num_envs",
    "model",
    "effort",
    "max_tokens",
    "max_steps",
    "agentic_max_turns",
    "agentic_wallclock_budget_s",
    "provider_name",
    "region",
    "snapshot_name",
    "volume_size",
    "observation_type",
    "action_space",
    "eval_version",
    "python",
    "watcher_dead_min",
    "watcher_cap_min",
    "memory_enabled",
    "memory_dir",
    "thinking",
)


def _opt(key: str) -> str:
    if key not in _OPTIONS or _OPTIONS[key] in (None, ""):
        raise RuntimeError(f"osworld-v2 config options.{key} is required")
    return str(_OPTIONS[key])


def _client_password() -> str:
    """The guest login secret. ``options.client_password_env`` names the environment variable that
    holds it (a credential, so it may come from the environment), else ``options.client_password``."""
    name = str(_OPTIONS.get("client_password_env") or "").strip()
    if name:
        value = os.environ.get(name, "")
        if not value:
            raise RuntimeError(f"osworld-v2 options.client_password_env names {name}, which is unset")
        return value
    return _opt("client_password")


def _flag(key: str) -> bool:
    return str(_OPTIONS.get(key, "")).strip().lower() in {"1", "true", "yes", "on"}


def _load_ids(path: Path) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    ids = raw["tasks"] if isinstance(raw, dict) else raw
    out = []
    for item in ids:
        text = str(item).strip()
        out.append(text.zfill(3) if text.isdigit() else text)
    return out


def _task_fields(tree: Path, task_id: str) -> tuple[str, str]:
    """Ask the frozen interpreter for instruction and related_apps. Do not import the task here."""
    script = (
        "import json, sys\n"
        "from task_loader import load_task_config\n"
        "cfg = load_task_config(None, task_id=sys.argv[1], base_dir='evaluation_examples', "
        "domain='tasks', eval_version='v2')\n"
        "apps = cfg.get('related_apps') or []\n"
        "if not isinstance(apps, str):\n"
        "    apps = ','.join(str(item) for item in apps)\n"
        "json.dump({'instruction': cfg.get('instruction') or '', 'related_apps': apps}, sys.stdout)\n"
    )
    proc = subprocess.run(
        [_opt("python"), "-c", script, task_id],
        cwd=tree,
        env=os.environ.copy(),  # credentials and website env already in the process
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"task {task_id} load failed: {proc.stderr[-500:]}")
    payload = json.loads(proc.stdout)
    return str(payload["instruction"]), str(payload["related_apps"])


class OSWorldV2Source(TaskSource):
    """Ids from test_v2.json; instruction and related_apps from the task loader."""

    def tasks(self, spec: BenchmarkSpec) -> Iterator[TaskItem]:
        global _OPTIONS
        _OPTIONS = dict(spec.options or {})
        tree = Path(_opt("tree"))
        catalog = Path(_OPTIONS.get("tasks_file") or tree / "evaluation_examples" / "test_v2.json")
        timeout = float(_opt("agentic_wallclock_budget_s"))
        ids = _load_ids(catalog)
        if spec.task_ids is not None:
            wanted = []
            for raw in spec.task_ids:
                text = str(raw).strip()
                wanted.append(text.zfill(3) if text.isdigit() else text)
            missing = [item for item in wanted if item not in set(ids)]
            if missing:
                raise KeyError(f"task id {missing[0]!r} not in benchmark {spec.name!r}")
            ids = wanted
        if spec.exclude_task_ids:
            excluded = set(spec.exclude_task_ids)
            ids = [item for item in ids if item not in excluded]
        items: list[TaskItem] = []
        for task_id in ids:
            instruction, related = _task_fields(tree, task_id)
            task = Task(
                task_id=task_id,
                problem_statement=instruction,
                benchmark=_NAME,
                extras={"related_apps": related},
            )
            ctx = TaskContext(
                image=None,
                benchmark_name=_NAME,
                agent_timeout_s=timeout,
            )
            items.append((task, ctx))
        yield from select_and_sample(items, spec)



_RUNNING_ROOT = Path(__file__).resolve().parents[3]


def _is_pinned(root: Path) -> bool:
    """A tree made by ``launch_evolve.sh --pin``: ``beagle-runs/<sha12>``."""
    return root.parent.name == "beagle-runs"


def _repo_worktrees(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(root), "worktree", "list", "--porcelain"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        return []
    return [Path(line[len("worktree "):]) for line in proc.stdout.splitlines() if line.startswith("worktree ")]


def resolve_watcher(configured: str, root: Path | None = None) -> Path:
    """The watcher file this beagle tree imports for ``options.watcher``.

    A relative path names a file of the running beagle tree (pinned or not), e.g.
    ``beagle/benchmarks/osworld_v2/osw_watch.py``. Outside a pinned tree an absolute
    configured path is used as is. In a pinned tree
    a path inside any worktree of this repository maps to the same relative
    path in the pin, so a later merge cannot change a running pinned run's
    watcher; any other path outside the pin is refused.
    """
    here = Path(root or _RUNNING_ROOT).resolve()
    path = Path(configured)
    if not path.is_absolute():
        return here / path
    if not _is_pinned(here):
        return path
    real = Path(os.path.realpath(path))
    if real.is_relative_to(here):
        return real
    for tree in _repo_worktrees(here):
        tree = Path(os.path.realpath(tree))
        if tree != here and real.is_relative_to(tree):
            return here / real.relative_to(tree)
    raise ValueError(
        f"options.watcher {configured} is outside the pinned tree {here} and every "
        "worktree of its repository; a pinned run would import code a merge can change"
    )


def write_instance_ids(native: Path) -> dict[str, str]:
    """R64: ``<episode dir>/instance.txt`` -- the VM instance id each episode ran on, bound
    after the run from native/runner.log (the frozen runner logs it per EnvProcess, not per
    episode; ``zero_table.episodes`` binds it). An unbound episode gets no file."""
    from beagle.benchmarks.osworld_v2 import zero_table as zt
    native = Path(native)
    eps = zt.episodes(native)
    written: dict[str, str] = {}
    for sample, directory in zt._samples(native).items():
        instance = (eps.get(sample) or {}).get("instance")
        if instance:
            (directory / "instance.txt").write_text(instance + "\n", encoding="utf-8")
            written[sample] = instance
    return written


def write_stall_counts(native: Path) -> dict[str, int]:
    """``native/stall_counts.json``: per-task stall-watchdog SIGTERMs of this run (R22).

    The run's INFRA stats for stalls; the rows behind it are ``native/stall_events.jsonl``.
    """
    from beagle.benchmarks.osworld_v2.stall_watchdog import stall_counts

    counts = stall_counts(str(native))
    try:
        (Path(native) / "stall_counts.json").write_text(
            json.dumps(counts, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass
    return counts


def _watcher_path() -> Path:
    return resolve_watcher(_opt("watcher"))


def write_watcher_stamp(native: Path) -> str:
    """Record the watcher file the run will import."""
    path = _watcher_path()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (Path(native) / "watcher.sha256").write_text(digest + "\n", encoding="utf-8")
    return digest

def _watcher():
    path = _watcher_path()
    spec = importlib.util.spec_from_file_location("osw_watch_v21", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import watcher {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _flags(module, task_dir: Path, task_id: str) -> list[str]:
    """DEAD / OVERCAP / ERR, using the watcher's own scan."""
    start, last = module.mtimes(task_dir)
    result = task_dir / "result.txt"
    now = module.time.time()
    end = result.stat().st_mtime if result.exists() else now
    idle = (now - last) / 60 if last else 0.0
    err, _integ, log_mins, _api = module.scan_logs(task_dir, task_id)
    mins = log_mins if (log_mins is not None and result.exists()) else (end - start) / 60
    flags: list[str] = []
    score = None
    if result.exists():
        try:
            score = float(result.read_text().strip().split()[0])
        except (OSError, ValueError, IndexError):
            score = None
    dead_min = float(_opt("watcher_dead_min"))
    cap_min = float(_opt("watcher_cap_min"))
    if score is None and not result.exists():
        if idle > dead_min:
            flags.append("DEAD")
        elif mins > cap_min:
            flags.append("OVERCAP")
    if err and (flags or score is None or score < module.PASS):
        flags.append("ERR")
    return flags


def _task_dir(root: Path, task_id: str) -> Path | None:
    if not root.exists():
        return None
    for path in root.rglob("result.txt"):
        if path.parent.name == task_id:
            return path.parent
    # A task dir can exist with logs and no result.txt.
    for path in root.rglob("*"):
        if path.is_dir() and path.name == task_id:
            return path
    return None



def _result_after_file_fetch(folder: Path) -> bool:
    """True when a file fetch failed and the episode still reached a Result."""
    log = folder / "eval.log"
    if not log.is_file():
        return False
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    last = -1
    for index, line in enumerate(lines):
        if "Failed to get file" in line:
            last = index
    if last < 0:
        return False
    return any("Result:" in line for line in lines[last + 1 :])


def _trace_num_turns(folder: Path | None) -> int | None:
    """``num_turns`` from harness_trace.json, or None when that file is absent."""
    _steps, turns = _trace_usage(folder)
    return turns


def _as_count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _trace_usage(folder: Path | None) -> tuple[int | None, int | None]:
    """Steps and turns the agent actually used.

    A harness may record both under ``cost``. OpenGCUA records one model call per
    outer step in ``num_turns``, so that count is both.
    """
    if folder is None:
        return None, None
    trace = Path(folder) / "harness_trace.json"
    if not trace.is_file():
        trace = Path(folder) / "logs" / "harness_trace.json"
    payload = None
    if trace.is_file():
        try:
            loaded = json.loads(trace.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            payload = loaded
    steps = turns = None
    if payload is not None:
        cost = payload.get("cost") if isinstance(payload.get("cost"), dict) else {}
        steps = _as_count(cost.get("steps"))
        if steps is None:
            steps = _as_count(payload.get("steps"))
        turns = _as_count(cost.get("turns"))
        if turns is None:
            turns = _as_count(payload.get("num_turns"))
        if steps is None:
            steps = _as_count(payload.get("num_turns"))
    if steps is None:
        traj = Path(folder) / "traj.jsonl"
        if traj.is_file():
            try:
                lines = [line for line in traj.read_text(encoding="utf-8").splitlines() if line.strip()]
            except OSError:
                lines = []
            if lines:
                steps = len(lines)
    return steps, turns


def _last_step(folder: Path) -> int:
    trace = folder / "harness_trace.json"
    if not trace.is_file():
        trace = folder / "logs" / "harness_trace.json"
    if not trace.is_file():
        return 0
    try:
        payload = json.loads(trace.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    turns = [event.get("turn") for event in payload.get("events") or [] if isinstance(event, dict)]
    nums = [turn for turn in turns if isinstance(turn, int)]
    return max(nums) if nums else len(payload.get("events") or [])


def _trace_ref(folder: Path):
    trace = folder / "harness_trace.json"
    if not trace.is_file():
        trace = folder / "logs" / "harness_trace.json"
    if trace.is_file():
        return TrajectoryRef(path=trace, format="harness-trace")
    return None



def _agent_command_failure(module, folder: Path, evidence: str) -> bool:
    """Same rule as the watcher: an agent-step command failure is not INFRA."""
    if "Failed to execute command" not in (evidence or ""):
        return False
    decide = getattr(module, "evidence_is_agent_command_failure", None)
    log = folder / "eval.log"
    if decide is None or not log.is_file():
        return False
    try:
        return bool(decide(log.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return False


def _outcome(task: Task, root: Path) -> TaskResult:
    """A score only when result.txt exists and the watcher did not flag infra."""
    folder = _task_dir(root, task.task_id)
    result_file = (folder / "result.txt") if folder else None
    flags: list[str] = []
    evidence = ""
    if folder is not None:
        try:
            flags = _flags(_watcher(), folder, task.task_id)
        except Exception as exc:  # noqa: BLE001 — a broken watcher is infra, not a score
            return TaskResult(
                task_id=task.task_id,
                benchmark=_NAME,
                status=RolloutStatus.FAILED,
                error=f"INFRA: watcher {type(exc).__name__}: {exc}",
                artifact_dir=folder,
            )
        if "ERR" in flags:
            module = _watcher()
            _err, _integ, _mins, _api = module.scan_logs(folder, task.task_id)
            evidence = _err or ""
            if _agent_command_failure(module, folder, evidence):
                flags = [name for name in flags if name != "ERR"]
                evidence = ""
    if folder is not None:
        from beagle.benchmarks.osworld_v2.episode_infra import read_infra_error
        infra = read_infra_error(folder)
        if infra:
            return TaskResult(
                task_id=task.task_id,
                benchmark=_NAME,
                status=RolloutStatus.FAILED,
                reward=None,
                error=infra,
                artifact_dir=folder,
            )
    has_file = result_file is not None and result_file.is_file()
    score = None
    if has_file:
        try:
            score = float(result_file.read_text(encoding="utf-8").strip().split()[0])
        except (OSError, ValueError, IndexError) as exc:
            return TaskResult(
                task_id=task.task_id,
                benchmark=_NAME,
                status=RolloutStatus.FAILED,
                error=f"INFRA: unreadable result.txt ({exc})",
                artifact_dir=folder,
            )
    crash_file = (folder / "crash.json") if folder is not None else None
    if crash_file is not None and crash_file.is_file():
        kind = "Exception"
        try:
            payload = json.loads(crash_file.read_text(encoding="utf-8"))
            err = str(payload.get("error") or "")
            kind = err.split(":", 1)[0].strip() or "Exception"
        except (OSError, ValueError):
            kind = "Exception"
        return TaskResult(
            task_id=task.task_id,
            benchmark=_NAME,
            status=RolloutStatus.FAILED,
            resolved=False,
            reward=0.0 if score is None else score,
            error=f"AGENT_CRASH: {kind}",
            artifact_dir=folder,
        )
    # A grader score stays. ERR/DEAD mark the trial failed and name the step;
    # they do not erase result.txt.
    kept = [name for name in ("ERR", "DEAD") if name in flags]
    if (
        has_file
        and "DEAD" not in flags
        and (
            "Could not find target tab matching URL" in evidence
            or (
                "Failed to get file" in evidence
                and folder is not None
                and _result_after_file_fetch(folder)
            )
        )
    ):
        return TaskResult(
            task_id=task.task_id,
            benchmark=_NAME,
            status=RolloutStatus.COMPLETED,
            resolved=score is not None and score > 0.99,
            reward=score,
            artifact_dir=folder,
            trajectory=_trace_ref(folder),
        )
    if has_file and kept:
        reason = ",".join(kept)
        if evidence:
            reason = f"{reason} {evidence}"
        return TaskResult(
            task_id=task.task_id,
            benchmark=_NAME,
            status=RolloutStatus.FAILED,
            resolved=False,
            reward=score,
            error=f"INFRA: {reason} at step {_last_step(folder)}",
            artifact_dir=folder,
            trajectory=_trace_ref(folder),
        )
    if not has_file or any(name in flags for name in ("DEAD", "OVERCAP", "ERR")):
        reason = "no result.txt" if not has_file else ",".join(
            name for name in ("DEAD", "OVERCAP", "ERR") if name in flags
        )
        if evidence:
            reason = f"{reason} {evidence}"
        return TaskResult(
            task_id=task.task_id,
            benchmark=_NAME,
            status=RolloutStatus.FAILED,
            reward=None,
            error=f"INFRA: {reason}",
            artifact_dir=folder,
        )
    return TaskResult(
        task_id=task.task_id,
        benchmark=_NAME,
        status=RolloutStatus.COMPLETED,
        resolved=score > 0.99,
        reward=score,
        artifact_dir=folder,
        trajectory=_trace_ref(folder),
    )



def _finish_episode(result: TaskResult, task: Task, agent, native: Path) -> None:
    """Post-job, per episode (docs/onboarding-an-agent.md §3.2/§3.3): ``result.tokens`` from the
    evolvee adapter's ``episode_usage`` (its own ``harness_trace.json`` shape, four buckets), and
    ``<episode>/agent/trajectory.json`` (ATIF) from the runner's ``traj.jsonl``. Best effort:
    an adapter without a usage parser leaves ``tokens`` empty; a failed conversion is logged."""
    folder = _task_dir(native, task.task_id)
    if folder is None:
        return
    usage = None
    parse = getattr(agent, "episode_usage", None)
    if callable(parse):
        try:
            usage = parse(folder)
        except Exception:  # noqa: BLE001 — a parse miss must never fail the run
            usage = None
    if usage is not None:
        result.tokens = usage.to_token_counts()
    from beagle.benchmarks.osworld_v2.atif import write_episode_trajectory
    write_episode_trajectory(folder, instruction=str(getattr(task, "instruction", "") or ""),
                             agent_name=str(getattr(agent, "name", "") or ""),
                             model_name=str(_OPTIONS.get("model") or "") or None, usage=usage)


def runner_num_envs(configured) -> int:
    """R41: the runner's --num_envs is the configured value, up to the launcher's VM cap
    (``eval_lock.config_env_cap(options.vm_cap)``, 15 by default). Above it the eval is refused,
    never clamped."""
    from beagle.benchmarks.osworld_v2.eval_lock import config_env_cap
    envs = int(configured)
    cap = config_env_cap(_OPTIONS.get("vm_cap"))
    if envs < 1:
        raise ValueError(f"osworld-v2 num_envs must be >= 1, got {envs}")
    if envs > cap:
        raise ValueError(
            f"osworld-v2 num_envs {envs} exceeds the VM cap {cap} (options.vm_cap minus the kept "
            f"instance); lower data.options.num_envs and protocol.num_envs")
    return envs


def harvest_teachers(native: Path, run_dir: Path) -> int:
    """Append this job's passing episodes to the teacher harvest index (R26).

    ``data.options.teacher_harvest``: the index path, or ``off``. Unset is off.
    A harvest failure is logged; it never fails the eval.
    """
    from beagle.benchmarks.osworld_v2 import harvest as harvest_mod

    target = str(_OPTIONS.get("teacher_harvest") or "").strip()
    if not target or target.lower() == "off":
        return 0
    try:
        rows = harvest_mod.harvest(native, index=Path(target).expanduser(), run_dir=run_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[osworld-v2] teacher harvest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    print(f"[osworld-v2] teacher harvest: {len(rows)} passing episode(s)", file=sys.stderr)
    return len(rows)


def write_seen_column(native: Path, checkout: Path, task_ids: list[str]) -> dict[str, bool | None]:
    """``native/seen.json``: per task, whether the evaluated checkout's memory/SEEN.json has
    seen it (R25). A checkout with no SEEN.json predates R25: every task is ``None``
    (unknown), never ``False``."""
    from beagle.benchmarks.osworld_v2 import seen as seen_mod

    path = Path(checkout) / seen_mod.SEEN_REL
    data = seen_mod.load(checkout) if path.is_file() else None
    column = {t: (seen_mod.is_seen(data, t) if data is not None else None) for t in task_ids}
    payload = {"source": seen_mod.SEEN_REL if data is not None else "absent", "seen": column}
    (Path(native) / "seen.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
    return column


_UNSET = object()


def _write_task_record(result: TaskResult, run_dir: Path, *, seen=_UNSET) -> None:
    """Beagle resume record. The native task dir is not modified.

    ``seen`` (R25) is the task's seen flag from the evaluated checkout's SEEN.json
    (``None`` when that checkout predates it); left out when the caller does not pass it.
    """
    native = result.artifact_dir
    steps, turns = _trace_usage(Path(native) if native else None)
    if turns is not None:
        result.num_turns = turns
    record_dir = Path(run_dir) / (result.benchmark or _NAME) / result.task_id
    result.artifact_dir = record_dir
    write_result_json(result)
    record_path = record_dir / "result.json"
    if record_path.is_file() and (steps is not None or turns is not None or seen is not _UNSET):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict):
            if steps is not None:
                payload["steps"] = steps
            if turns is not None:
                payload["turns"] = turns
            if seen is not _UNSET:
                payload["seen"] = seen
            record_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result.artifact_dir = native


def _native_result(task: Task, run_dir: Path) -> TaskResult | None:
    """A finished trial the native runner wrote, when beagle has no result.json.

    A killed run leaves result.txt and never reaches ``_write_task_record``.
    ``--resume`` reruns only tasks with no result, so a readable score has to
    come back from ``completed``. A task directory that has traces and no
    result.txt stays missing and is run again.
    """
    folder = _task_dir(Path(run_dir) / "native", task.task_id)
    if folder is None:
        return None
    result_file = folder / "result.txt"
    if not result_file.is_file():
        return None
    try:
        score = float(result_file.read_text(encoding="utf-8").strip().split()[0])
    except (OSError, ValueError, IndexError) as exc:
        return TaskResult(
            task_id=task.task_id,
            benchmark=_NAME,
            status=RolloutStatus.FAILED,
            resolved=False,
            reward=None,
            error=f"INFRA: unreadable result.txt ({exc})",
            artifact_dir=folder,
        )
    return TaskResult(
        task_id=task.task_id,
        benchmark=_NAME,
        status=RolloutStatus.COMPLETED,
        resolved=score > 0.99,
        reward=score,
        artifact_dir=folder,
        trajectory=_trace_ref(folder),
    )


def _detach_checkout(dest: Path, ref: str) -> None:
    """Check out ``ref`` in a clone of a local bare repo (branch or sha)."""
    attempts = [ref, f"origin/{ref}"]
    errors = []
    for name in attempts:
        proc = subprocess.run(
            ["git", "-C", str(dest), "checkout", "--quiet", "--detach", name],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0:
            return
        errors.append((proc.stderr or proc.stdout or "").strip())
    raise RuntimeError(
        f"could not checkout {ref} in {dest}: {errors[-1] if errors else 'no attempt'}"
    )



_ENTRY_MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def _entry_module(checkout: Path) -> str:
    """Module named by manifest.yaml ``entry:`` (the part before the class)."""
    manifest = checkout / "manifest.yaml"
    entry = ""
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("entry:"):
                entry = stripped.split(":", 1)[1].strip().strip("'\"")
                break
    module = entry.split(":", 1)[0].strip()
    if not _ENTRY_MODULE_RE.fullmatch(module):
        raise RuntimeError(f"manifest entry {entry!r} is not an importable module")
    return module


_MODEL_SLOT_FIELDS = ("model_env", "base_url_env", "api_key_env")


def _preflight_model_slots(checkout: Path) -> str | None:
    """Fail when a manifest model slot's env value is empty. None means all set.

    Reads models.<slot>.model_env / base_url_env / api_key_env. A manifest with
    no models section is not a model-slot evolvee. Does not print values.
    """
    manifest = checkout / "manifest.yaml"
    if not manifest.is_file():
        return None
    import yaml

    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return None
    for name, slot in models.items():
        if not isinstance(slot, dict):
            return f"evolvee model slot {name} is empty"
        for field in _MODEL_SLOT_FIELDS:
            var = str(slot.get(field) or "").strip()
            if not var or not os.environ.get(var, "").strip():
                shown = var or str(name)
                return f"evolvee model slot {shown} is empty"
    return None


def _preflight_evolvee_import(checkout: Path, python: str) -> str | None:
    """Import the evolvee entry module in a subprocess. None means it loaded.

    The subprocess cwd is the evolvee root, before any guest is provisioned.
    """
    try:
        module = _entry_module(checkout)
    except RuntimeError as exc:
        return f"evolvee import failed: {exc}"
    env = os.environ.copy()
    prior = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(checkout) + (os.pathsep + prior if prior else "")
    proc = subprocess.run(
        [python, "-c", f"import {module}"],
        cwd=str(checkout),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return None
    detail = (proc.stderr or proc.stdout or "").strip()
    if not detail:
        detail = f"exit {proc.returncode}"
    else:
        detail = [line for line in detail.splitlines() if line.strip()][-1].strip()
    return f"evolvee import failed: {detail}"


def _materialize_evolvee(agent, run_dir: Path) -> tuple[Path, str]:
    """Clone the eval agent's AgentSource into this run and return (checkout, label).

    The frozen tree's harness_agentic package is not the agent under test.
    """
    src = agent.source() if agent is not None and callable(getattr(agent, "source", None)) else None
    repo = getattr(src, "repo", "") if src is not None else ""
    ref = (getattr(src, "ref", None) or "HEAD") if src is not None else ""
    if not repo:
        raise RuntimeError(
            "osworld-v2 refuses to run harness_agentic from the frozen tree; "
            "the eval agent has no AgentSource repo@ref"
        )
    key = hashlib.sha256(f"{repo}@{ref}".encode()).hexdigest()[:16]
    dest = Path(run_dir) / "checkouts" / key
    if not (dest / "harness" / "agent.py").is_file():
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", repo, str(dest)], check=True)
        _detach_checkout(dest, ref)
    agent_py = dest / "harness" / "agent.py"
    if not agent_py.is_file():
        raise RuntimeError(
            f"checkout {dest} has no harness/agent.py; not using the frozen tree"
        )
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    env_dir = dest / "env"
    if env_dir.is_dir():
        from beagle.benchmarks.osworld_v2.env_apply import apply_env_patches
        apply_env_patches(dest, env_dir)
    return dest, f"{repo}@{ref} HEAD={head}"


class OSWorldV2Harness(NativeRunnerHarness):
    """One batch of the plugin driver against a checkout of the eval agent's AgentSource."""

    def rollout(
        self,
        agent,
        items: list[TaskItem],
        *,
        runtime: ContainerRuntime,
        run_dir: Path,
        parallelism: int = 1,
        retry=None,
        timeout_multiplier: float = 1.0,
        debug_max_agent_wall_time_sec: float | None = None,
        attempt: int = 0,
        resuming: bool = False,
    ) -> Iterable[TaskResult]:
        del runtime, retry, timeout_multiplier, debug_max_agent_wall_time_sec, attempt, resuming
        if not items:
            return
        if not _OPTIONS:
            raise RuntimeError("osworld-v2 options were not loaded; data.options is required")
        tree = Path(_opt("tree"))
        native = Path(run_dir) / "native"
        native.mkdir(parents=True, exist_ok=True)
        write_watcher_stamp(native)
        ids = [task.task_id for task, _ctx in items]
        meta = native / "selected_tasks.json"
        meta.write_text(json.dumps({"tasks": ids}), encoding="utf-8")
        envs = runner_num_envs(_opt("num_envs"))
        print(f"[osworld-v2] runner num_envs {envs} (configured {_opt('num_envs')})", file=sys.stderr)
        checkout, label = _materialize_evolvee(agent, Path(run_dir))
        (native / "evolvee_checkout.txt").write_text(label + "\n", encoding="utf-8")
        print(f"[osworld-v2] agent checkout {label}", file=sys.stderr)
        failure = _preflight_evolvee_import(checkout, _opt("python"))
        if failure is None:
            failure = _preflight_model_slots(checkout)
        if failure:
            print(failure, file=sys.stderr)
            (native / "not_started").write_text(failure + "\n", encoding="utf-8")
            for task, _ctx in items:
                result = TaskResult(
                    task_id=task.task_id,
                    benchmark=_NAME,
                    status=RolloutStatus.CANCELLED,
                    resolved=False,
                    reward=None,
                    error=failure,
                    artifact_dir=native,
                )
                _write_task_record(result, run_dir)
                yield result
            return
        cmd = [
            _opt("python"),
            str(Path(__file__).resolve().parent / "runner.py"),
            "--repo-root", str(tree),
            "--agent", "harness.agent:HarnessAgent",
            "--num_envs", str(envs),
            "--memory_enabled", _opt("memory_enabled"),
            "--memory_dir", str(checkout / "memory"),
            "--thinking", _opt("thinking"),
            "--result_dir", str(native),
            "--test_all_meta_path", str(meta),
            "--test_config_base_dir", str(tree / "evaluation_examples"),
            "--model", _opt("model"),
            "--effort", _opt("effort"),
            "--max_tokens", _opt("max_tokens"),
            "--max_steps", _opt("max_steps"),
            "--agentic_max_turns", _opt("agentic_max_turns"),
            "--agentic_wallclock_budget_s", _opt("agentic_wallclock_budget_s"),
            "--provider_name", _opt("provider_name"),
            "--region", _opt("region"),
            "--snapshot_name", _opt("snapshot_name"),
            "--volume_size", _opt("volume_size"),
            "--observation_type", _opt("observation_type"),
            "--action_space", _opt("action_space"),
            "--eval_version", _opt("eval_version"),
            "--client_password", _client_password(),
            "--cache_dir", str(_OPTIONS.get("cache_dir") or (tree / "cache")),
        ]
        if _flag("no_thinking"):
            cmd.append("--no-thinking")
        if _flag("headless"):
            cmd.append("--headless")
        if _flag("save_model_eval_raw_info"):
            cmd.append("--save_model_eval_raw_info")
        log = native / "runner.log"
        with log.open("w", encoding="utf-8") as handle:
            child_env = os.environ.copy()
            # Credentials and the existing guest/website environment stay.
            # These four are flags, so a shell value cannot override the config.
            for key in ("MEMORY", "MEMORY_DIR", "HARNESS_THINKING", "SMOKE_ENVS"):
                child_env.pop(key, None)
            # The checkout must precede other entries so harness.agent resolves
            # there. The frozen tree has no harness package; the driver also
            # inserts --repo-root for desktop_env and task_loader.
            prior = child_env.get("PYTHONPATH", "")
            child_env["PYTHONPATH"] = str(checkout) + (os.pathsep + prior if prior else "")
            proc = subprocess.run(
                cmd,
                cwd=tree,
                env=child_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if proc.returncode != 0:
            (native / "runner.exit").write_text(str(proc.returncode), encoding="utf-8")
        write_stall_counts(native)
        try:
            write_instance_ids(native)                       # R64
        except Exception:  # noqa: BLE001 — bookkeeping must not fail a rollout
            pass
        from beagle.benchmarks.osworld_v2.episode_infra import void_eval_log_infra
        for sample, kind in void_eval_log_infra(native).items():      # R61: never scored 0
            print(f"[osworld-v2] {sample}: INFRA {kind} (result.txt -> result.txt.void)", file=sys.stderr)
        harvest_teachers(native, Path(run_dir))
        seen_by_task = write_seen_column(native, checkout, [task.task_id for task, _ctx in items])
        for task, _ctx in items:
            result = _outcome(task, native)
            if result.error is None and proc.returncode != 0 and result.reward is None:
                result.error = f"INFRA: runner exit {proc.returncode}"
                result.status = RolloutStatus.FAILED
                result.reward = None
            _finish_episode(result, task, agent, native)
            _write_task_record(result, run_dir, seen=seen_by_task.get(task.task_id))
            yield result

    def completed(
        self, items: list[TaskItem], *, run_dir: Path
    ) -> list[TaskResult]:
        done: list[TaskResult] = []
        for task, _ctx in items:
            path = Path(run_dir) / _NAME / task.task_id / "result.json"
            recorded = read_result_json(path) if path.is_file() else None
            if recorded is None:
                recorded = _native_result(task, Path(run_dir))
            if recorded is not None:
                native = _task_dir(Path(run_dir) / "native", task.task_id)
                if native is not None:
                    recorded.artifact_dir = native
                done.append(recorded)
        return done


class OSWorldV2Grader(InBandGrader):
    """Mean of written rewards. A missing reward is unmeasured, not a zero."""

    def __init__(self) -> None:
        super().__init__(resolved_threshold=_PASS_THRESHOLD)

    def grade(self, results, *, runtime, run_dir, parallelism: int = 1):
        del runtime, parallelism
        measured = [row for row in results if row.reward is not None]
        unmeasured = [row.task_id for row in results if row.reward is None]
        per_task = {row.task_id: row.reward for row in measured}
        per_task["unmeasured"] = unmeasured
        score = (sum(row.reward for row in measured) / len(measured)) if measured else 0.0
        num_resolved = sum(
            1 for row in measured
            if row.error is None and row.reward > 0.99
        )
        report = GradeReport(
            num_tasks=len(results),
            num_resolved=num_resolved,
            score=score,
            eval_dir=run_dir,
            per_task=per_task,
            num_unmeasured=len(unmeasured),
        )
        return report


@register(_NAME)
class OSWorldV2(Benchmark):
    """Frozen OSWorld-V2. Pass iff the in-band score is greater than 0.99."""

    name = _NAME

    def source(self) -> TaskSource:
        return OSWorldV2Source()

    def evolve_hooks(self, block: dict | None = None):
        """DarwinX's seams for OSWorld-V2 (:class:`~.hooks.OSWorldEvolveHooks`), configured from
        the campaign's benchmark block (``options``)."""
        from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
        return OSWorldEvolveHooks(block)

    def harness(self, env_import_path: str | None = None) -> BenchmarkHarness:
        if env_import_path:
            import warnings
            warnings.warn(
                f"{self.name}: env_import_path is ignored; guests come from run_multienv_claude.py",
                stacklevel=2,
            )
        return OSWorldV2Harness()

    def grader(self) -> Grader:
        return OSWorldV2Grader()


__all__ = ["OSWorldV2", "OSWorldV2Source", "OSWorldV2Harness"]
