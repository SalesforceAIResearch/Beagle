"""Map a task's related_apps tokens onto skill directories that exist.

One function, used by the runner and by the pipeline's folder list. A token
matches a directory when both are equal after lowercasing and removing "_"
and "-". google-chrome and browser are chrome. A task with more than one
token also gets multi_apps when that skill file exists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_CHROME_ALIASES = {
    "google-chrome": "chrome",
    "browser": "chrome",
}


def _tokens(related_apps) -> list[str]:
    if related_apps is None:
        return []
    if isinstance(related_apps, str):
        parts = related_apps.split(",")
    else:
        parts = list(related_apps)
    return [str(part).strip() for part in parts if str(part).strip()]


def _normalize(name: str) -> str:
    return name.strip().lower().replace("_", "").replace("-", "")


def resolve(related_apps, memory_dir) -> list[str]:
    """Existing skill directories for these tokens, in token order.

    ``memory_dir`` is the directory that contains one folder per skill.
    A folder counts only when it contains ``SKILL.md``. ``multi_apps`` is
    appended when the task names more than one app and that file exists.
    """
    tokens = _tokens(related_apps)
    root = Path(memory_dir) if memory_dir else None
    by_norm: dict[str, list[str]] = {}
    if root is not None and root.is_dir():
        for child in sorted(path for path in root.iterdir() if path.is_dir()):
            if not (child / "SKILL.md").is_file():
                continue
            by_norm.setdefault(_normalize(child.name), []).append(child.name)
    chosen: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        aliased = _CHROME_ALIASES.get(token.strip().lower(), token.strip())
        for name in by_norm.get(_normalize(aliased), []):
            if name in seen:
                continue
            seen.add(name)
            chosen.append(name)
    if (
        len(tokens) > 1
        and root is not None
        and (root / "multi_apps" / "SKILL.md").is_file()
        and "multi_apps" not in seen
    ):
        chosen.append("multi_apps")
    return chosen


def skill_injection(related_apps, memory_dir) -> dict:
    """Resolved dirs, the skill text, and the sha256 of each injected file."""
    resolved = resolve(related_apps, memory_dir)
    root = Path(memory_dir) if memory_dir else None
    injected: list[str] = []
    digests: dict[str, str] = {}
    pieces: list[str] = []
    for name in resolved:
        if root is None:
            continue
        path = root / name / "SKILL.md"
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if not text:
            continue
        injected.append(name)
        pieces.append(text)
        digests[name] = hashlib.sha256(raw).hexdigest()
    return {
        "related_apps": resolved,
        "task_apps": _tokens(related_apps),
        "injected": injected,
        "sha256": digests,
        "skills": "\n\n".join(pieces),
    }


def write_skill_inject(directory, record: dict) -> None:
    """Write skill_inject.json. An empty match still writes the file."""
    if not directory:
        return
    path = Path(directory) / "skill_inject.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "related_apps": list(record.get("related_apps") or []),
        "task_apps": list(record.get("task_apps") or []),
        "injected": list(record.get("injected") or []),
        "sha256": dict(record.get("sha256") or {}),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
