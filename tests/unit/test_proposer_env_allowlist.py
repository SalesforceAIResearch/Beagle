"""R15: inside the proposer sandbox, the child env is an allowlist applied by sandbox_enter.

The campaign process carries every host credential. A sandboxed proposer (``proposer_sandbox``)
must see only PATH, HOME, LANG/LC_*, TERM, TMPDIR and its backend's own variables, and a read
of its own ``/proc/self/environ`` is a DENY in the reads audit. All values here are fakes.

Ported from osworld-v2's test_proposer_env_allowlist_1123, adapted: the spawned-stage test runs
only as root (it builds a mount namespace); the host shape's env (proposer_sandbox off) is
MAIN's and is pinned in test_claude_code_proposer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from beagle.algorithms.darwinx.vendor.evolve import sandbox, sandbox_enter

ENTER = Path(sandbox_enter.__file__)
FAKE = "fake-value-r15"
PARENT = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TERM": "dumb",
    "TMPDIR": "/tmp",
    "GITLAB_PRIVATE_TOKEN": FAKE,
    "OPENAI_API_KEY": FAKE,
    "HF_TOKEN": FAKE,
    "AWS_REGION": "us-east-2",
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
    "ANTHROPIC_API_KEY": FAKE,
    "DISABLE_TELEMETRY": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CURSOR_API_KEY": FAKE,
}
CLAUDE_KEYS = {"ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "DISABLE_TELEMETRY",
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"}
BASE_KEYS = {"PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR"}


@pytest.mark.parametrize("backend, extra", [
    ("claude-code", CLAUDE_KEYS),
    ("claude_code", CLAUDE_KEYS),
    ("cursor", {"CURSOR_API_KEY"}),
    ("cursor-agent", {"CURSOR_API_KEY"}),
    ("", set()),
    ("monet_code", set()),
])
def test_child_env_is_the_allowlist(backend, extra) -> None:
    env = sandbox_enter.child_env(dict(PARENT, HOME="/h", CURSOR_AUTH_TOKEN=FAKE), backend)
    if backend.startswith("cursor"):
        extra = extra | {"CURSOR_AUTH_TOKEN"}
    assert set(env) == BASE_KEYS | extra


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root (sudo -n unshare --mount builds the namespace)")
@pytest.mark.parametrize("backend", ["claude-code", "cursor"])
def test_spawned_stage_sees_only_the_allowlist(tmp_path, backend) -> None:
    stage = tmp_path / "stage"
    home = stage / "home"
    stage.mkdir()
    spec = {"sandbox": str(stage), "binds": [], "hide": [], "uid": os.getuid(), "gid": os.getgid(),
            "home": str(home), "source_home": str(tmp_path), "backend": backend}
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    child = "import json, os; print(json.dumps(dict(os.environ)))"
    argv = ["env", "-i", *(f"{k}={v}" for k, v in PARENT.items()), f"HOME={tmp_path}",
            "sudo", "-n", "-E", "unshare", "--mount", "--propagation", "private", "--",
            sys.executable, str(ENTER), str(spec_path), "--", sys.executable, "-c", child]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    seen = json.loads(proc.stdout.strip().splitlines()[-1])
    own = CLAUDE_KEYS if backend == "claude-code" else {"CURSOR_API_KEY"}
    assert set(seen) <= BASE_KEYS | own, sorted(seen)
    assert seen["HOME"] == str(home)
    assert "GITLAB_PRIVATE_TOKEN" not in seen
    assert FAKE not in json.dumps({k: v for k, v in seen.items() if k not in own})


def test_write_spec_records_the_backend(tmp_path) -> None:
    root = tmp_path / "iter_1" / "analyze"
    root.mkdir(parents=True)
    path = sandbox.write_spec(root, tmp_path / "monet", stage="analyze", backend="claude-code")
    assert json.loads(path.read_text())["backend"] == "claude-code"


@pytest.mark.parametrize("path", [
    "/proc/self/environ", "/proc/self/cmdline", "/proc/self", "/proc/thread-self/environ",
    "/proc/1234/environ", "/proc/1/environ", "proc/self/environ",
])
def test_proc_self_and_environ_are_denied(path) -> None:
    assert sandbox.deny_reason(path) == "proc_environ"


def test_proc_reads_in_the_audit_are_deny() -> None:
    report, denies = sandbox.reads_report("analyze", [
        {"kind": "path", "path": "/proc/self/environ"},
        {"kind": "shell", "command": "cat /proc/$$/environ | tr '\\0' '\\n'", "workingDirectory": "/var/tmp/x"},
        {"kind": "shell", "command": "xargs -0 -n1 < /proc/self/environ", "workingDirectory": ""},
        {"kind": "path", "path": "/proc/cpuinfo"},
    ])
    assert [reason for _where, reason in denies] == ["proc_environ"] * 3
    assert report.splitlines()[1].endswith("\tDENY\tproc_environ")
    assert report.splitlines()[-1].endswith("\tok")


def test_the_sandbox_passes_the_child_url_through() -> None:
    """From osworld-v2's test_proposer_base_url_1123 (sandbox part): the relay URL the editor
    sets in the child env survives the allowlist."""
    assert "ANTHROPIC_BASE_URL" in sandbox_enter.BACKEND_ENV["claude-code"]
