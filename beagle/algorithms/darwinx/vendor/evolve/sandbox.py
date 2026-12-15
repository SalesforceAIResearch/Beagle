"""Per-stage sandbox for the proposer stages (``proposer_sandbox``; off by default).

The proposer process runs with a stage directory as its workspace, inside a private mount
namespace (``sandbox_enter``). Network is unchanged. The stage directory holds:

* ``context/``: copies of the failing and teacher trajectories and the task instruction texts;
* the evolvee's skill directory (its skill root, e.g. ``memory/``), a bind of the worktree, so
  what the proposer writes there lands in the worktree;
* stripped copies of the lane trees (the ``allow`` directories of the benchmark's
  ``EvolveHooks.lane_scope``), host paths removed;
* ``prompt.md``, the prompt with host paths rewritten; a fresh ``home/``.

A private tmpfs covers the invoking user's home, ``/tmp`` and ``/var/tmp``. Only the stage
directory, its ``home/``, the skill bind and the proposer CLI install (read-only) are bound
back. The agent still runs as the invoking user.

What is host-specific comes from a :class:`Policy` built from the run's config:
``sandbox_hide_paths`` (directories covered with a second tmpfs and denied in the reads audit)
and ``sandbox_strip_globs`` (path globs denied in the reads audit and stripped from the prompt
and the copied trees; an absolute glob's existing directories are covered too).

After the call, ``iter_<i>_reads.txt`` lists every file the session log shows opened. A denied
path rejects the iteration with ``sandbox_breach`` before mini-eval.
"""
from __future__ import annotations

import fnmatch
import glob as _glob
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SANDBOX_ROOT = Path("/var/tmp/beagle-proposer-sandboxes")
SANDBOX_SETUP_EXIT = 91
SANDBOX_INEFFECTIVE_EXIT = 93

#: The proposer's own process env (``/proc/self/*``, ``/proc/<pid>/environ``).
_PROC_RE = re.compile(r"(?:^|/)proc/(?:self|thread-self)(?:/|$)|(?:^|/)proc/[^/]+/environ$")
#: The same in a shell command, where the pid may be ``$$`` or ``$PPID``.
_PROC_IN_COMMAND = re.compile(r"/proc/(?:self|thread-self)\b|/proc/[^\s/'\"]+/environ\b")

_DENY_NAMES = {
    "eval.log": "eval.log",
    "result.json": "result.json",
}


@dataclass(frozen=True)
class Policy:
    """The host-specific part of the sandbox, from the run's config.

    ``hide``: absolute directories (``sandbox_hide_paths``). ``strip_globs``: path globs
    (``sandbox_strip_globs``, ``fnmatch`` syntax: ``*`` also matches ``/``). ``home``: the
    invoking user's home, covered with tmpfs and stripped from text ("" = not stripped).
    """

    hide: tuple[str, ...] = ()
    strip_globs: tuple[str, ...] = ()
    home: str = ""

    @classmethod
    def from_config(cls, hide_paths, strip_globs, home: str | Path | None = None) -> Policy:
        hide = tuple(str(p).rstrip("/") for p in (hide_paths or []) if str(p).strip("/"))
        globs = tuple(str(g) for g in (strip_globs or []) if str(g))
        return cls(hide=hide, strip_globs=globs, home=str(home if home is not None else Path.home()))


_NO_POLICY = Policy()


def deny_reason(path: str, policy: Policy | None = None) -> str | None:
    """Why ``path`` is forbidden, or None when the sandbox may open it.

    Fixed: the proposer's own env (``proc_environ``), grader files (``eval.log``,
    ``result.json``), task files (``task_py``) and results trees. Configured: a path inside a
    ``hide`` directory (``hidden:<name>``) or matching a strip glob (``strip_glob:<glob>``).
    """
    policy = policy or _NO_POLICY
    text = str(path).replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    if _PROC_RE.search(text):
        return "proc_environ"
    if name in _DENY_NAMES:
        return _DENY_NAMES[name]
    if name.startswith("task_") and name.endswith(".py"):
        return "task_py"
    if "/results/" in text or text.rstrip("/").endswith("/results"):
        return "results"
    stripped = text.rstrip("/")
    for hidden in policy.hide:
        if hidden + "/" in text or stripped.endswith(hidden):
            return f"hidden:{hidden.rsplit('/', 1)[-1]}"
    for pattern in policy.strip_globs:
        if fnmatch.fnmatchcase(text, pattern) or fnmatch.fnmatchcase(stripped, pattern):
            return f"strip_glob:{pattern}"
    return None


def sandbox_rules_block(edit_roots: list[str], owned_files: list[str]) -> str:
    """The sandbox's rules in plain language, appended to the analyze / implement prompts under
    ``proposer_sandbox`` (CLAUDE.md: a rule that rejects a candidate is also shown to the
    proposer). The read rules restate :func:`deny_reason`'s fixed categories; ``edit_roots`` are
    the directories this node may edit (the skill root, plus the lane's ``allow`` prefixes for a
    lane node; "" = the checkout root); ``owned_files`` are the pipeline's bookkeeping files."""
    roots = [f"`{r.strip('/')}/`" if r.strip("/") else "the workspace root" for r in edit_roots] or [
        "the workspace root"]
    graders = ", ".join(f"`{name}`" for name in sorted(_DENY_NAMES))
    owned = ", ".join(f"`{name}`" for name in owned_files)
    return (
        "\n\n## Sandbox rules\n\n"
        "- This stage runs in a sandbox. The workspace is a copy prepared for this stage: the "
        "trajectories and task instructions you may use are under `context/`.\n"
        "- Read only inside the workspace. Directories outside it are covered or hidden. Reading "
        "a hidden or covered path, `/proc/self`, `/proc/thread-self` or any process's "
        f"`/proc/<pid>/environ`, a grader file ({graders}, `task_*.py`) or anything under a "
        "`results/` directory is denied, and one denied read ends the iteration with no "
        "evaluation.\n"
        f"- Edit files only under {', '.join(roots)}. Edits anywhere else in the workspace are "
        "not kept.\n"
        f"- {owned} files belong to the pipeline: do not read, create, edit or delete them; a "
        "write to one is reverted and recorded.\n"
    )


def files_from_log(text: str) -> list[dict]:
    """Tool calls from the proposer's stream-json log, not strace or fanotify.

    Cursor: ``readToolCall`` and ``grepToolCall`` keep their path argument. A grep
    records the directory it was pointed at, not each file ripgrep opened.
    ``shellToolCall`` keeps ``command`` and ``workingDirectory``.
    ``globToolCall`` keeps ``globPattern`` and ``targetDirectory``. Shell and
    glob rows are every started call, in order. Path rows are de-duplicated.
    Claude Code: the ``tool_use`` blocks of ``assistant`` events (:func:`_claude_row`).
    """
    opened: list[dict] = []
    seen: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("type") == "assistant":
            for use in _claude_tool_uses(evt):
                row = _claude_row(use)
                if row is None:
                    continue
                if row["kind"] == "path":
                    if row["path"] in seen:
                        continue
                    seen.add(row["path"])
                opened.append(row)
            continue
        if evt.get("type") != "tool_call" or evt.get("subtype") != "started":
            continue
        tool = evt.get("tool_call")
        if not isinstance(tool, dict):
            continue
        for key in ("readToolCall", "grepToolCall"):
            body = tool.get(key)
            if not isinstance(body, dict):
                continue
            args = body.get("args") or body.get("params") or {}
            if not isinstance(args, dict):
                continue
            raw = args.get("path") or args.get("filePath") or args.get("targetFile")
            if not raw:
                continue
            path = str(raw)
            if path in seen:
                continue
            seen.add(path)
            opened.append({"kind": "path", "path": path})
        shell = tool.get("shellToolCall")
        if isinstance(shell, dict):
            args = shell.get("args") or shell.get("params") or {}
            if isinstance(args, dict):
                opened.append({
                    "kind": "shell",
                    "command": str(args.get("command") or ""),
                    "workingDirectory": str(args.get("workingDirectory") or ""),
                })
        glob = tool.get("globToolCall")
        if isinstance(glob, dict):
            args = glob.get("args") or glob.get("params") or {}
            if isinstance(args, dict):
                opened.append({
                    "kind": "glob",
                    "globPattern": str(args.get("globPattern") or ""),
                    "targetDirectory": str(args.get("targetDirectory") or ""),
                })
        edit = tool.get("editToolCall")
        if isinstance(edit, dict):
            args = edit.get("args") or edit.get("params") or {}
            if isinstance(args, dict):
                opened.append({
                    "kind": "edit",
                    "path": str(args.get("path") or args.get("filePath") or ""),
                })
    return opened


#: Claude Code tools whose input names a path, by the key that holds it.
_CLAUDE_PATH_TOOLS = {"Read": "file_path", "LS": "path", "NotebookRead": "notebook_path"}
_CLAUDE_EDIT_TOOLS = {"Edit": "file_path", "MultiEdit": "file_path", "Write": "file_path",
                      "NotebookEdit": "notebook_path"}


def _claude_tool_uses(evt: dict) -> list[dict]:
    message = evt.get("message")
    if not isinstance(message, dict):
        return []
    return [part for part in message.get("content") or []
            if isinstance(part, dict) and part.get("type") == "tool_use"]


def _claude_row(use: dict) -> dict | None:
    """One ``iter_<i>_reads.txt`` record from a Claude Code ``tool_use`` block.

    Read/LS keep the path. Grep keeps its ``path`` (the directory or file it was
    pointed at, ``.`` when absent), as for cursor's grep. Glob keeps ``pattern`` and
    ``path``. Bash keeps ``command``. Edit/MultiEdit/Write/NotebookEdit keep the path.
    Any other tool (plan exit, todo list, sub-agent) opens nothing itself.
    """
    name = str(use.get("name") or "")
    args = use.get("input") if isinstance(use.get("input"), dict) else {}
    if name in _CLAUDE_PATH_TOOLS:
        raw = args.get(_CLAUDE_PATH_TOOLS[name])
        return {"kind": "path", "path": str(raw)} if raw else None
    if name == "Grep":
        return {"kind": "path", "path": str(args.get("path") or ".")}
    if name == "Glob":
        return {"kind": "glob", "globPattern": str(args.get("pattern") or ""),
                "targetDirectory": str(args.get("path") or "")}
    if name == "Bash":
        return {"kind": "shell", "command": str(args.get("command") or ""), "workingDirectory": ""}
    if name in _CLAUDE_EDIT_TOOLS:
        return {"kind": "edit", "path": str(args.get(_CLAUDE_EDIT_TOOLS[name]) or "")}
    return None


def has_claude_tool_events(text: str) -> bool:
    """True when the stream holds at least one Claude Code ``tool_use`` block."""
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(evt, dict) and evt.get("type") == "assistant" and _claude_tool_uses(evt):
            return True
    return False


_ABS_IN_COMMAND = re.compile(r"/[A-Za-z0-9._~+/-]+")


def command_deny(command: str, where: str, policy: Policy | None = None) -> tuple[str, str | None]:
    """Deny a shell call for its cwd or any absolute path inside the command."""
    reason = deny_reason(where, policy) if where else None
    if reason:
        return where, reason
    proc = _PROC_IN_COMMAND.search(command or "")
    if proc:
        return proc.group(0), "proc_environ"
    for match in _ABS_IN_COMMAND.findall(command or ""):
        hit = deny_reason(match, policy)
        if hit:
            return match, hit
    return where, None


def _cell(value: str) -> str:
    """One TSV field. Newlines and tabs are escaped so the call stays one row."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def classify_reads(paths: list[str], policy: Policy | None = None) -> list[tuple[str, str | None]]:
    return [(path, deny_reason(path, policy)) for path in paths]


def sandbox_stage_effective(text: str, stage: str) -> bool:
    """True when ``stage`` has a ``$ ls -A`` block and the check found no leak.

    A missing block means sandbox_enter never ran. ``unexpected:`` or
    ``missing:`` means a listed directory showed something other than the
    bound names (or a bound name did not show).
    """
    header = f"# {stage}"
    lines = (text or "").splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == header:
            start = index + 1
            break
    if start is None:
        return False
    section: list[str] = []
    for line in lines[start:]:
        if line.startswith("# "):
            break
        section.append(line)
    saw_ls = False
    for line in section:
        if line.startswith("$ ls -A "):
            saw_ls = True
        if line.startswith(("unexpected:", "missing:")):
            return False
    return saw_ls


def covered_trees(policy: Policy) -> list[str]:
    """Host directories to cover with a second tmpfs. Only existing directories: every
    ``hide`` directory, then every directory an absolute strip glob names."""
    found: list[str] = []
    for path in policy.hide:
        if Path(path).is_dir() and path not in found:
            found.append(path)
    for pattern in policy.strip_globs:
        if not pattern.startswith("/"):
            continue
        for path in sorted(_glob.glob(pattern)):
            if Path(path).is_dir() and path not in found:
                found.append(path)
    return found


def hide_paths(policy: Policy) -> list[str]:
    """Directory trees the sandbox must not be able to read."""
    return covered_trees(policy)


def rewrite_prompt(prompt: str, replacements: list[tuple[str, str]], policy: Policy | None = None) -> str:
    """Replace absolute paths with sandbox-relative ones, longest first."""
    text = prompt or ""
    pairs = [(src, dst) for src, dst in replacements if src]
    for src, dst in sorted(pairs, key=lambda item: len(item[0]), reverse=True):
        text = text.replace(src, dst)
    return strip_host_paths(text, policy)


_OUTSIDE = "outside-workspace"


def strip_host_paths(text: str, policy: Policy | None = None) -> str:
    """Remove absolute host paths: anything under the policy's home or a hide directory, and
    any absolute path matching a strip glob. Other absolute paths (a guest's) stay."""
    policy = policy or _NO_POLICY
    out = text or ""
    roots = sorted({r.rstrip("/") for r in (policy.home, *policy.hide) if r and r.strip("/")},
                   key=len, reverse=True)
    if roots:
        pattern = re.compile(
            "(?:" + "|".join(re.escape(r) for r in roots) + r")(?![A-Za-z0-9._~+-])(?:/[A-Za-z0-9._~+-]+)*")
        out = pattern.sub(_OUTSIDE, out)
    if policy.strip_globs:
        out = _ABS_IN_COMMAND.sub(
            lambda m: _OUTSIDE if any(fnmatch.fnmatchcase(m.group(0), g) for g in policy.strip_globs)
            else m.group(0), out)
    return out


def _strip_tree(root: Path, policy: Policy | None = None) -> None:
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\0" in raw[:1024]:
            continue
        try:
            body = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        stripped = strip_host_paths(body, policy)
        if stripped != body:
            path.write_text(stripped, encoding="utf-8")


def _mirror_tree(src: Path, dst: Path, policy: Policy | None = None) -> None:
    """Copy a worktree directory onto the sandbox filesystem, then strip host paths.

    Bind mounts are invisible to a file search that stays on this filesystem, so a lane
    tree is a copy (an empty bind is what sent an agent out to the host checkout).
    """
    if not src.is_dir():
        return
    for path in src.rglob("*"):
        if path.is_symlink():
            continue
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if path.is_file():
            _copy_bytes(path, target)
    _strip_tree(dst, policy)


def _copy_bytes(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def prepare_sandbox(
    root: Path,
    monet: Path,
    *,
    failing: list[tuple[str, Path]],
    teachers: list[tuple[str, Path]],
    instructions: dict[str, str],
    prompt: str,
    path_rewrites: list[tuple[str, str]] | None = None,
    bind: str = "memory",
    mirror: tuple[str, ...] | list[str] = (),
    policy: Policy | None = None,
) -> tuple[Path, str]:
    """Create the sandbox tree. Bind mounts are applied later, in the namespace.

    ``bind`` is the worktree directory bound in (the skill root); ``mirror`` the worktree
    directories copied in, host paths stripped. Returns the sandbox directory and the prompt
    text with outside paths rewritten to ``context/`` paths.
    """
    root = Path(root)
    if root.exists():
        for child in sorted(root.rglob("*"), reverse=True):
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    root.mkdir(parents=True, exist_ok=True)
    names = [bind, *[m for m in mirror if m != bind]]
    for name in [*names, "context"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "context" / "failing").mkdir()
    (root / "context" / "teachers").mkdir()
    (root / "context" / "instructions").mkdir()
    rewrites = list(path_rewrites or [])
    for sample, src in failing:
        if not src.is_file() or src.name in {"eval.log", "result.json"}:
            continue
        dest = root / "context" / "failing" / sample / "traj.jsonl"
        _copy_bytes(src, dest)
        rewrites.append((str(src), f"context/failing/{sample}/traj.jsonl"))
    for task, src in teachers:
        if not src.is_file() or src.name in {"eval.log", "result.json"}:
            continue
        dest = root / "context" / "teachers" / task / src.name
        _copy_bytes(src, dest)
        rewrites.append((str(src), f"context/teachers/{task}/{src.name}"))
        sibling = src.parent / "traj.jsonl"
        if sibling.is_file() and sibling != src:
            twin = root / "context" / "teachers" / task / "traj.jsonl"
            _copy_bytes(sibling, twin)
            rewrites.append((str(sibling), f"context/teachers/{task}/traj.jsonl"))
    for task, body in instructions.items():
        (root / "context" / "instructions" / f"{task}.txt").write_text(body or "")
    monet = Path(monet)
    for name in names[1:]:
        _mirror_tree(monet / name, root / name, policy)
    rewrites.append((str(monet), "."))
    parent = monet.parent
    if parent != monet:
        rewrites.append((str(parent), "."))
    rewritten = rewrite_prompt(prompt, rewrites, policy)
    (root / "prompt.md").write_text(rewritten)
    return root, rewritten


def bind_spec(root: Path, monet: Path, bind: str = "memory") -> list[dict[str, str]]:
    """The skill directory only. Lane trees stay the stripped copies."""
    src = Path(monet) / bind
    if not bind or not src.is_dir():
        return []
    return [{"src": str(src), "dst": str(Path(root) / bind)}]


def command_prefix(spec_path: Path) -> list[str]:
    enter = Path(__file__).with_name("sandbox_enter.py")
    return [
        "sudo", "-n", "-E",
        "unshare", "--mount", "--propagation", "private",
        "--",
        sys.executable,
        str(enter),
        str(spec_path),
        "--",
    ]


_TMP_COVER = ("/tmp", "/var/tmp")
# Names that stay visible at / because those mounts are not covered.
_ROOT_SYSTEM = frozenset({
    "bin", "bin.usr-is-merged", "boot", "dev", "etc", "home", "lib",
    "lib.usr-is-merged", "lib32", "lib64", "libx32", "lost+found", "media",
    "mnt", "opt", "proc", "root", "run", "sbin", "sbin.usr-is-merged",
    "snap", "srv", "sys", "tmp", "usr", "var", "cdrom",
})


def cover_roots(policy: Policy) -> list[str]:
    """The tmpfs roots: the invoking user's home (when it is not ``/``), ``/tmp``, ``/var/tmp``."""
    home = (policy.home or "").rstrip("/")
    return ([home] if home and home not in _TMP_COVER else []) + list(_TMP_COVER)


def _install_mount(home: Path, share: str, binary: str) -> dict | None:
    """A CLI install under ``~/.local/share/<share>`` to bind read-only, plus the
    ``~/.local/bin/<binary>`` symlink when it resolves inside that directory."""
    directory = Path(home) / ".local" / "share" / share
    if not directory.is_dir():
        return None
    link = directory.parent.parent / "bin" / binary
    target = ""
    if link.is_symlink():
        raw = os.readlink(link)
        resolved = raw if raw.startswith("/") else str((link.parent / raw).resolve())
        prefix = str(directory) + "/"
        if resolved == str(directory) or resolved.startswith(prefix):
            target = resolved
    return {"dir": str(directory), "link": str(link) if target else "", "target": target}


def agent_mount(home: Path | None = None) -> dict | None:
    """The cursor-agent install to bind read-only, plus the bin symlink."""
    return _install_mount(Path(home) if home is not None else Path.home(), "cursor-agent", "cursor-agent")


def claude_mount(home: Path | None = None) -> dict | None:
    """The Claude Code install to bind read-only, plus the ``~/.local/bin/claude`` symlink.

    The installer keeps each version as one binary under ``~/.local/share/claude/versions``
    and points ``~/.local/bin/claude`` at it. Only a link that resolves inside that
    directory is recreated in the sandbox.
    """
    found = _install_mount(Path(home) if home is not None else Path.home(), "claude", "claude")
    if found and found["target"] == found["dir"]:
        return {**found, "link": "", "target": ""}
    return found


def _bound_children(directory: str, bound: list[str]) -> set[str]:
    """First path component of each bound directory under ``directory``."""
    base = directory.rstrip("/") or "/"
    names: set[str] = set()
    for raw in bound:
        if not raw:
            continue
        path = "/" + str(raw).lstrip("/")
        if base == "/":
            rest = path.lstrip("/")
        elif path == base or path.startswith(base + "/"):
            rest = path[len(base):].lstrip("/")
        else:
            continue
        if rest:
            names.add(rest.split("/", 1)[0])
    return names


def write_spec(root: Path, monet: Path, *, policy: Policy | None = None, uid: int | None = None,
               gid: int | None = None, check_path: Path | None = None, stage: str = "",
               backend: str = "", bind: str = "memory") -> Path:
    """Allow-list spec. The check file lives inside the stage directory.

    ``backend`` picks which fixed set of credential variables ``sandbox_enter`` keeps
    in the child env (see ``sandbox_enter.child_env``); it cannot name variables.

    That directory is bound back, so the listing survives the tmpfs. The
    pipeline copies it onto ``iter_<i>_sandbox_check.txt`` after the process
    exits. The skill directory is a bind of the worktree; lane trees are not.
    """
    policy = policy or Policy.from_config([], [])
    del check_path
    root = Path(root)
    home = root / "home"
    user_home = Path(policy.home) if policy.home else Path.home()
    bind_back = [{"src": str(root), "dst": str(root)}]
    bind_back.extend(bind_spec(root, monet, bind))
    bind_back.append({"src": str(home), "dst": str(home)})
    symlink: dict[str, str] = {}
    agent = agent_mount(user_home)
    if agent is not None:
        bind_back.append({"src": agent["dir"], "dst": agent["dir"], "ro": True})
        if agent["link"] and agent["target"]:
            symlink = {"path": agent["link"], "target": agent["target"]}
    symlinks: list[dict[str, str]] = []
    claude = claude_mount(user_home)
    if claude is not None:
        bind_back.append({"src": claude["dir"], "dst": claude["dir"], "ro": True})
        if claude["link"] and claude["target"]:
            symlinks.append({"path": claude["link"], "target": claude["target"]})
    spec = {
        "sandbox": str(root),
        "binds": [],
        "hide": hide_paths(policy),
        "cover": cover_roots(policy),
        "bind_back": bind_back,
        "symlink": symlink,
        "symlinks": symlinks,
        "root_allow": sorted(name for name in os.listdir("/") if name not in {".", ".."}),
        "uid": os.getuid() if uid is None else uid,
        "gid": os.getgid() if gid is None else gid,
        "check_path": str(root / "namespace_check.txt"),
        "stage": stage,
        "home": str(home),
        "source_home": str(user_home),
        "backend": str(backend or ""),
    }
    path = root.parent / f"{root.name}_spec.json"
    path.write_text(json.dumps(spec))
    return path


def reads_report(stage: str, records: list[dict], policy: Policy | None = None) -> tuple[str, list[tuple[str, str]]]:
    """``iter_<i>_reads.txt`` rows. Path, shell, and glob calls share this file."""
    denies: list[tuple[str, str]] = []
    lines = [f"# {stage}"]
    if not records:
        lines.append(f"{stage}\t(none)\tok")
    for item in records:
        kind = item.get("kind")
        if kind == "shell":
            command = str(item.get("command") or "")
            cwd = str(item.get("workingDirectory") or "")
            where, reason = command_deny(command, cwd, policy)
            row = f"{stage}\tshell\t{_cell(command)}\t{_cell(cwd)}"
        elif kind == "edit":
            where = str(item.get("path") or "")
            reason = deny_reason(where, policy)
            row = f"{stage}\tedit\t{_cell(where)}"
        elif kind == "glob":
            where = str(item.get("targetDirectory") or "")
            reason = deny_reason(where, policy) if where else None
            row = f"{stage}\tglob\t{_cell(str(item.get('globPattern') or ''))}\t{_cell(where)}"
        else:
            where = str(item.get("path") or "")
            reason = deny_reason(where, policy)
            row = f"{stage}\t{where}"
        if reason:
            lines.append(f"{row}\tDENY\t{reason}")
            denies.append((where, reason))
        else:
            lines.append(f"{row}\tok")
    return "\n".join(lines) + "\n", denies


def format_namespace_check(
    stage: str,
    listing: dict[str, str] | None = None,
    bound: list[str] | None = None,
    root_allow: list[str] | None = None,
    cover: list[str] | None = None,
) -> tuple[str, bool]:
    """``ls -A`` of ``/`` and of each tmpfs root (``cover``; default: the invoking user's
    home, ``/tmp`` and ``/var/tmp``).

    ``/`` may show the system directories recorded in ``root_allow`` (or the
    built-in system set). The tmpfs roots may show only the first
    component of a bound directory. Anything else aborts the stage. A bound
    component that does not show aborts too.
    """
    bound = [str(item) for item in (bound or []) if item]
    roots = list(cover) if cover is not None else cover_roots(Policy.from_config([], []))
    lines = [f"# {stage}"]
    leaked = False
    for directory in ["/", *roots]:
        if listing is None:
            import subprocess
            proc = subprocess.run(["ls", "-A", directory], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                leaked = True
                lines.append(f"$ ls -A {directory}")
                lines.append((proc.stderr or "ls failed").strip())
                continue
            names = [item for item in (proc.stdout or "").splitlines() if item.strip()]
        else:
            names = [item for item in (listing.get(directory) or "").splitlines() if item.strip()]
        children = _bound_children(directory, bound)
        if directory == "/":
            allowed = set(root_allow or _ROOT_SYSTEM) | children
            extra = [name for name in names if name not in allowed]
            missing: list[str] = []
        else:
            allowed = children
            extra = [name for name in names if name not in allowed]
            missing = sorted(allowed - set(names))
        lines.append(f"$ ls -A {directory}")
        if names:
            lines.extend(names)
        else:
            lines.append("(empty)")
        if extra or missing:
            leaked = True
            if extra:
                lines.append("unexpected: " + " ".join(extra))
            if missing:
                lines.append("missing: " + " ".join(missing))
    return "\n".join(lines) + "\n", leaked


def wrapper_command(spec_path: Path) -> list[str]:
    """The only mount-namespace prefix. Verbatim, no secrets."""
    return command_prefix(spec_path)
