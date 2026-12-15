"""Enter a proposer stage's mount namespace, then exec the proposer CLI.

Run as root via ``sudo unshare --mount`` (``sandbox.command_prefix``; only with
``proposer_sandbox``). The namespace is mount-private. Network is unchanged. When the spec
has ``cover``, a private tmpfs goes over each listed root (the invoking user's home, ``/tmp``
and ``/var/tmp``), and only the stage directory, its fresh HOME, the skill bind and the CLI
installs are bound back. The installs are read-only. The exec env is an allowlist
(:func:`child_env`, R15). Exit 91 when the namespace cannot be built, so the pipeline does
not fall open.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SETUP_EXIT = 91

#: The only variables the proposer process sees, whatever the caller's env holds.
BASE_ENV = ("PATH", "HOME", "LANG", "TERM", "TMPDIR")
#: Plus the backend's own. The spec names a backend, never a variable.
BACKEND_ENV = {
    "claude-code": ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "DISABLE_TELEMETRY",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"),
    "cursor": ("CURSOR_API_KEY", "CURSOR_AUTH_TOKEN"),
}
_BACKEND_ALIASES = {"claude_code": "claude-code", "cursor-agent": "cursor"}


def child_env(environ: dict[str, str], backend: str) -> dict[str, str]:
    """The exec env: ``BASE_ENV``, ``LC_*``, and the backend's set. Unknown backend: base only."""
    name = _BACKEND_ALIASES.get(str(backend or ""), str(backend or ""))
    keep = set(BASE_ENV) | set(BACKEND_ENV.get(name, ()))
    return {k: v for k, v in environ.items() if k in keep or k.startswith("LC_")}


def _mount(args: list[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(detail or " ".join(args))


def _helper_source(path: Path, covers: list[Path], saved: dict[str, Path]) -> Path:
    text = path.as_posix()
    for cover in covers:
        root = cover.as_posix().rstrip("/") or "/"
        if text == root or text.startswith(root + "/"):
            rest = text[len(root):].lstrip("/")
            helper = saved[root]
            return helper / rest if rest else helper
    return path


def _tmpfs_mode(cover: Path) -> str:
    """Sticky world-writable tmp. The home root stays private."""
    if cover.as_posix().rstrip("/") in {"/tmp", "/var/tmp"}:
        return "1777"
    return "755"


def _release_host_view(helper: Path, saved: dict[str, Path]) -> None:
    """Unmount this process's saved host view and remove its directory."""
    for dest in reversed(list(saved.values())):
        subprocess.run(["umount", str(dest)], capture_output=True, text=True, check=False)
        try:
            dest.rmdir()
        except OSError:
            pass
    try:
        helper.rmdir()
    except OSError:
        pass
    if helper.exists():
        raise RuntimeError(f"host view still mounted: {helper}")


def _apply_allow_list(spec: dict) -> None:
    """Tmpfs the cover roots and bind back only the spec's directories.

    Host views are held under ``/run/beagle-sandbox-host-<pid>`` only long enough to mount
    the bind-backs, then unmounted before the agent runs. Each stage gets its
    own directory so two concurrent stages do not unmount each other.
    """
    covers = [Path(item) for item in spec.get("cover") or []]
    if not covers:
        return
    _mount(["mount", "--make-rprivate", "/"])
    helper = Path(f"/run/beagle-sandbox-host-{os.getpid()}")
    helper.mkdir(parents=True, exist_ok=False)
    saved: dict[str, Path] = {}
    try:
        for cover in covers:
            root = cover.as_posix().rstrip("/") or "/"
            dest = helper / root.strip("/").replace("/", "-")
            dest.mkdir(parents=True, exist_ok=True)
            _mount(["mount", "--bind", root, str(dest)])
            saved[root] = dest
        for cover in covers:
            _mount([
                "mount", "-t", "tmpfs", "-o", f"nosuid,nodev,mode={_tmpfs_mode(cover)}",
                "tmpfs", cover.as_posix(),
            ])
        for item in spec.get("bind_back") or []:
            src = _helper_source(Path(item["src"]), covers, saved)
            dst = Path(item["dst"])
            if not src.is_dir():
                raise RuntimeError(f"bind source missing: {item['src']}")
            dst.mkdir(parents=True, exist_ok=True)
            _mount(["mount", "--bind", str(src), str(dst)])
            if item.get("ro"):
                _mount(["mount", "-o", "remount,bind,ro", str(dst)])
        for link in [spec.get("symlink") or {}, *(spec.get("symlinks") or [])]:
            if not (link.get("path") and link.get("target")):
                continue
            path = Path(link["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink() or path.exists():
                path.unlink()
            os.symlink(link["target"], path)
    finally:
        _release_host_view(helper, saved)


def _apply_legacy(spec: dict) -> None:
    for bind in spec.get("binds") or []:
        src = Path(bind["src"])
        dst = Path(bind["dst"])
        if not src.is_dir():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        _mount(["mount", "--bind", str(src), str(dst)])
    for hide in spec.get("hide") or []:
        path = Path(hide)
        if not path.is_dir():
            continue
        _mount(["mount", "-t", "tmpfs", "-o", "ro,mode=0000", "tmpfs", str(path)])


_MODEL_KEYS = ("model", "selectedModel", "hasChangedDefaultModel")


def prepare_home(
    home: Path,
    source_home: Path | None = None,
    *,
    uid: int | None = None,
    gid: int | None = None,
) -> Path:
    """Fresh HOME for one stage. Sessions and indexes stay on the host.

    Copies ``auth.json`` and a ``cli-config.json`` with the model fields
    removed. Called as root, before setuid: the tree is chowned to the spec
    uid/gid, the directory is mode 700, and ``auth.json`` is mode 600. The
    caller sets ``HOME`` to this directory before exec and deletes it after
    the stage.
    """
    home = Path(home)
    source = Path(source_home) if source_home is not None else Path.home()
    if home.exists():
        shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True, exist_ok=True)
    managed_cursor = home / ".cursor"
    managed_cursor.mkdir(parents=True, exist_ok=True)
    real_auth = source / ".config" / "cursor" / "auth.json"
    if real_auth.is_file():
        managed_auth_dir = home / ".config" / "cursor"
        managed_auth_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_auth, managed_auth_dir / "auth.json")
    cfg: dict = {}
    real_cfg = source / ".cursor" / "cli-config.json"
    if real_cfg.is_file():
        try:
            parsed = json.loads(real_cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, dict):
            cfg = dict(parsed)
    for key in _MODEL_KEYS:
        cfg.pop(key, None)
    cfg.setdefault("version", 1)
    cfg.setdefault("permissions", {"allow": [], "deny": []})
    cfg.setdefault("approvalMode", "allowlist")
    cfg.setdefault("sandbox", {"mode": "disabled", "networkAccess": "user_config_with_defaults"})
    (managed_cursor / "cli-config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if uid and os.geteuid() == 0:
        owner = int(uid)
        group = int(gid or 0)
        for path in [home, *home.rglob("*")]:
            os.chown(path, owner, group)
        os.chmod(home, 0o700)
        auth = home / ".config" / "cursor" / "auth.json"
        if auth.is_file():
            os.chmod(auth, 0o600)
    return home


def _apply_hides(spec: dict) -> None:
    """Second layer: tmpfs any host tree that is still visible after the allow-list."""
    for hide in spec.get("hide") or []:
        path = Path(hide)
        if not path.is_dir():
            continue
        _mount(["mount", "-t", "tmpfs", "-o", "ro,mode=0000", "tmpfs", str(path)])


def apply_spec(spec: dict) -> None:
    sandbox = Path(spec["sandbox"])
    if not sandbox.is_dir():
        raise RuntimeError(f"sandbox missing: {sandbox}")
    if spec.get("cover"):
        _apply_allow_list(spec)
        _apply_hides(spec)
    else:
        _apply_legacy(spec)
    os.chdir(sandbox)
    uid = int(spec.get("uid") or 0)
    gid = int(spec.get("gid") or 0)
    if uid and uid != os.getuid():
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)


def _load_sandbox():
    import importlib.util
    src = Path(__file__).with_name("sandbox.py")
    loaded = importlib.util.spec_from_file_location("beagle_sandbox_check", src)
    if loaded is None or loaded.loader is None:
        raise RuntimeError("check helper missing")
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    return module


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[2] != "--":
        sys.stderr.write("usage: sandbox_enter.py spec.json -- command\n")
        return SETUP_EXIT
    try:
        spec = json.loads(Path(argv[1]).read_text())
    except Exception as exc:  # noqa: BLE001 — setup must not fall open
        sys.stderr.write(f"sandbox setup failed: {exc}\n")
        return SETUP_EXIT
    module = None
    check_path = str(spec.get("check_path") or "")
    if check_path:
        try:
            module = _load_sandbox()
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"sandbox setup failed: {exc}\n")
            return SETUP_EXIT
    home = str(spec.get("home") or "")
    if home:
        try:
            prepare_home(
                Path(home),
                Path(spec["source_home"]) if spec.get("source_home") else None,
                uid=int(spec.get("uid") or 0),
                gid=int(spec.get("gid") or 0),
            )
        except Exception as exc:  # noqa: BLE001 — setup must not fall open
            sys.stderr.write(f"sandbox setup failed: {exc}\n")
            return SETUP_EXIT
    try:
        apply_spec(spec)
    except Exception as exc:  # noqa: BLE001 — setup must not fall open
        sys.stderr.write(f"sandbox setup failed: {exc}\n")
        return SETUP_EXIT
    if home:
        os.environ["HOME"] = home
    cmd = argv[3:]
    if not cmd:
        sys.stderr.write("sandbox setup failed: no command\n")
        return SETUP_EXIT
    if module is not None:
        bound = [str(item.get("dst") or "") for item in spec.get("bind_back") or []]
        report, leaked = module.format_namespace_check(
            str(spec.get("stage") or "stage"),
            bound=bound,
            root_allow=list(spec.get("root_allow") or []),
            cover=[str(item) for item in spec.get("cover") or []],
        )
        path = Path(check_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(report)
        except OSError as exc:
            sys.stderr.write(f"sandbox setup failed: {exc}\n")
            return SETUP_EXIT
        if leaked:
            sys.stderr.write("sandbox not effective\n")
            return int(module.SANDBOX_INEFFECTIVE_EXIT)
    try:
        os.execvpe(cmd[0], cmd, child_env(dict(os.environ), str(spec.get("backend") or "")))
    except OSError as exc:
        sys.stderr.write(f"sandbox exec failed: {exc}\n")
        return SETUP_EXIT
    return SETUP_EXIT


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
