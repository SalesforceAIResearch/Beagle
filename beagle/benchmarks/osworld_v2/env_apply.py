"""Apply env/*.patch onto a harness tree.

The frozen patches name harness_agentic/. The evolvee tree names harness/.
Rewrite the prefix, then apply with patch -p1, the same strip the runner uses.
A patch whose added lines are already in the tree is already applied.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


class EnvPatchError(RuntimeError):
    pass


def apply_env_patches(repo_root: Path, patch_dir: Path) -> None:
    """Apply every env/*.patch in name order. Raise EnvPatchError on a real miss."""
    root = Path(repo_root)
    directory = Path(patch_dir)
    if not directory.is_dir():
        return
    for patch in sorted(directory.glob("*.patch")):
        rewritten = _rewrite(patch.read_text(encoding="utf-8", errors="replace"))
        if _added_lines_present(rewritten, root):
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as handle:
            handle.write(rewritten)
            tmp = handle.name
        try:
            proc = subprocess.run(
                ["patch", "-p1", "--forward", "--batch", "-d", str(root), "-i", tmp],
                capture_output=True,
                text=True,
            )
        finally:
            Path(tmp).unlink(missing_ok=True)
        if proc.returncode != 0 and not _added_lines_present(rewritten, root):
            detail = (proc.stdout or proc.stderr or "").strip().replace("\n", " ")
            raise EnvPatchError(f"patch {patch.name} failed {detail[:300]}")


def _rewrite(text: str) -> str:
    return text.replace("harness_agentic/", "harness/")


def _added_lines_present(text: str, repo_root: Path) -> bool:
    path: str | None = None
    added: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw.startswith("b/"):
                raw = raw[2:]
            path = raw
            continue
        if path and line.startswith("+") and not line.startswith("+++"):
            body = line[1:]
            if body.strip():
                added.setdefault(path, []).append(body)
    if not added:
        return False
    for rel, lines in added.items():
        file_path = repo_root / rel
        if not file_path.is_file():
            return False
        blob = file_path.read_text(encoding="utf-8", errors="replace")
        for body in lines:
            if body not in blob:
                return False
    return True
