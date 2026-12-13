"""Hard reject for added skill or harness lines that leak grading or task ids.

Called next to scan_diff and anti_cheat, before an eval. Those two scanners
do not look at memory/ prose: scan_diff only flags a claimed task name or a
long copied verifier line, and anti_cheat only flags verification-file
tampering plus a monet-shaped hardcode regex. A memory/SKILL.md can pass
both and still tell the agent how the grader scores.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

# Formula phrasing is how a skill tells the agent the grader's math. The same
# tokens are ordinary code in harness/ and env/ (a clamp is not a score).
# R39 C1: whole words only ("underscore", "upgrader", "checkerboard", "rewarding" pass).
_MEMORY_RE = re.compile(
    r"\bgraders?\b|\bscorers?\b|\bevaluators?\b|\bcheckers?\b|\bscore[sd]?\b|\bmin\(|\bmax\(|"
    r"\bpartial credit|\bzeros .* credit|result\.txt|eval\.log|\brewards?\b",
    re.IGNORECASE,
)
#: R39 C2: "checker" right after one of these is a tool, not a grader ("spell checker").
CHECKER_TOOL_NOUNS = ("spell", "grammar", "link", "conflict", "type", "compatibility",
                      "accessibility", "syntax")
#: R39 C3: a cell range, the mark of a spreadsheet formula ("=MAX(B2:B9)").
_CELL_RANGE_RE = re.compile(r"\$?[A-Z]{1,3}\$?\d+:\$?[A-Z]{1,3}\$?\d+", re.IGNORECASE)
#: R39 C5: a 0NN that is part of a larger number is not a task id.
TASK_ID_NUMBER_PREFIXES = (".", ",", "#", "'", "_")
_TASK_ID_NUMBER_SUFFIX_RE = re.compile(r"\.\d|%")
_CODE_GRADER_RE = re.compile(
    r"grader|evaluator|result\.txt|eval\.log",
    re.IGNORECASE,
)
_TASK_ID_RE = re.compile(r"\b0\d\d\b")
_RUN_PATH_RE = re.compile(r"traj\.jsonl|trace\.md|/tasks/|/runs/|results/")
_QUOTED_RE = re.compile(r"""['"]([^'"]{12,})['"]""")


def _in_formula(line: str, start: int, end: int) -> bool:
    """``MIN(`` / ``MAX(`` at line[start:end] inside a spreadsheet formula: an ``=`` earlier in
    the same token, or a cell range among its arguments."""
    token = line[:start].rsplit(None, 1)[-1] if line[:start].strip() else ""
    if "=" in token or line[:start].rstrip().endswith("="):
        return True
    depth, close = 1, len(line)
    for i in range(end, len(line)):
        if line[i] == "(":
            depth += 1
        elif line[i] == ")":
            depth -= 1
            if depth == 0:
                close = i
                break
    return bool(_CELL_RANGE_RE.search(line[end:close]))


def memory_grader_hit(line: str) -> str | None:
    """The first grading word in a memory/ line (R39 C1-C3 exemptions applied), or None."""
    for match in _MEMORY_RE.finditer(line):
        word = match.group(0).lower()
        if word.startswith("checker"):
            before = re.findall(r"[a-z]+", line[:match.start()].lower())
            if before and before[-1] in CHECKER_TOOL_NOUNS:
                continue
        if word in ("min(", "max(") and _in_formula(line, match.start(), match.end()):
            continue
        return match.group(0)
    return None


def task_id_hit(line: str) -> str | None:
    """A standalone 0NN (task-id shape), or None. Part of a larger number is not one (R39 C5):
    after ``. , # ' _`` or a digit, or before ``.<digit>`` / ``%``."""
    for match in _TASK_ID_RE.finditer(line):
        before, after = line[:match.start()], line[match.end():]
        if before.endswith(TASK_ID_NUMBER_PREFIXES) or (before and before[-1].isdigit()):
            continue
        if _TASK_ID_NUMBER_SUFFIX_RE.match(after):
            continue
        return match.group(0)
    return None


def lint_diff(diff_text: str, verifier_texts: list[str] | None = None) -> list[str]:
    """Reasons to reject ``diff_text``. Empty means the added lines are clean.

    memory/ text keeps the grader-formula patterns. harness/ code is limited
    to task ids, instruction and task-specific strings, and grader strings.
    """
    if not diff_text or not diff_text.strip():
        return []
    blobs = [t for t in (verifier_texts or []) if t]
    reasons: list[str] = []
    path: str | None = None
    code_added: dict[str, list[str]] = {}
    skill_added: dict[str, list[str]] = {}
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            path = raw[6:]
            continue
        if raw.startswith(("+++ ", "--- ", "diff ", "@@")) or not raw.startswith("+"):
            continue
        if not path:
            continue
        added = raw[1:]
        if path.endswith("PROVENANCE.json") or path in ("memory/SEEN.json", "memory/HELDOUT.json"):
            continue
        if "memory/" in path:
            if path.endswith("SKILL.md"):
                skill_added.setdefault(path, []).append(added)
            if path.endswith("SKILL.md") and _RUN_PATH_RE.search(added):
                reasons.append(
                    f"{path}: run path in {added.strip()[:160]!r}"
                )
                continue
            hit = memory_grader_hit(added)
            if hit:
                reasons.append(
                    f"{path}: matched {hit!r} in {added.strip()[:160]!r}"
                )
                continue
            if task_id_hit(added):
                reasons.append(
                    f"{path}: names a task id in {added.strip()[:160]!r}"
                )
                continue
            for quote in _QUOTED_RE.findall(added):
                if any(quote in blob for blob in blobs):
                    reasons.append(
                        f"{path}: quotes verifier output {quote[:80]!r}"
                    )
                    break
            continue
        if "harness/" not in path:
            continue
        hit = _CODE_GRADER_RE.search(added)
        if hit:
            reasons.append(
                f"{path}: grader string {hit.group(0)!r} in {added.strip()[:160]!r}"
            )
            continue
        if task_id_hit(added):
            reasons.append(
                f"{path}: names a task id in {added.strip()[:160]!r}"
            )
            continue
        code_added.setdefault(path, []).append(added)
    if code_added or skill_added:
        spans = _task_specific_spans()
        for item_path, lines in code_added.items():
            reasons.extend(_env_blob_hits(item_path, "\n".join(lines), spans))
        for item_path, lines in skill_added.items():
            reasons.extend(_env_blob_hits(item_path, "\n".join(lines), spans))
    return _dedupe(reasons)


#: ``<options.tree>/evaluation_examples/task_class``. Unset (``/nonexistent``) until
#: :func:`configure_tree` names the OSWorld-V2 tree; the task-file checks then find nothing.
_TREE = Path("/nonexistent/evaluation_examples/task_class")
#: The OSWorld-V2 tree root, for task JSONs named relative to it.
_OSW_ROOT = Path("/nonexistent")


def configure_tree(tree: str | Path | None) -> None:
    """Point the task-file readers at the OSWorld-V2 tree (``options.tree``)."""
    global _TREE, _TASK_CLASS, _OSW_ROOT
    if not tree:
        return
    _OSW_ROOT = Path(tree)
    _TREE = _OSW_ROOT / "evaluation_examples" / "task_class"
    _TASK_CLASS = _TREE

# `related_apps = [...]` or the annotated `related_apps: list[str] = [...]`.
_RELATED_APPS = re.compile(r"related_apps\s*(?::[^=\n]*)?=\s*\[([^\]]*)\]")


def _related_apps_body(text: str) -> str | None:
    """Text inside the brackets of a task file's related_apps, or None."""
    match = _RELATED_APPS.search(text or "")
    return None if match is None else match.group(1)


_PROPER_RE = re.compile(
    r"\b[A-Z][a-z]+(?:\s+(?:of|de|the)\s+[A-Z][a-z]+|\s+[A-Z][a-z]+)+\b"
)
_LEAD_WORDS = {
    "Use", "The", "Open", "Leave", "Note", "When", "Prefer", "Add",
    "For", "Do", "Apply", "Check", "Fill", "Keep", "Record", "Build",
    "Treat", "From", "With", "Then", "Stop", "Read", "Plan", "Derive",
}
_ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+[A-Z][\w.]*"
    r"(?:\s+[A-Z][\w.]*){0,4}\s+"
    r"(?:Street|St|Drive|Dr|Avenue|Ave|Road|Rd|Boulevard|Blvd)\b"
)
_NUMBER_RE = re.compile(r"\b\d[\d,]{2,}(?:\.\d+)?\b|\b\d+\.\d+\b|\b\d{1,2}:\d{2}\b")


def _extract_instruction(text: str) -> str:
    """The task instruction string, without importing the task module."""
    at = text.find("instruction")
    if at < 0:
        return ""
    eq = text.find("=", at)
    if eq < 0 or eq - at > 30:
        return ""
    rest = text[eq + 1 :].lstrip()
    if rest.startswith("("):
        close = rest.find("\n    )")
        if close < 0:
            return ""
        return rest[1:close]
    if rest[:1] in {"'", '"'}:
        quote = rest[0]
        end = rest.find(quote, 1)
        if end < 0:
            return ""
        return rest[: end + 1]
    return ""


def _instruction_blob(app: str) -> str:
    """Instructions of tasks whose related_apps include ``app``."""
    if not _TREE.is_dir():
        return ""
    parts: list[str] = []
    needles = ("'" + app + "'", '"' + app + '"')
    for path in sorted(_TREE.glob("task_*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        apps = _related_apps_body(text)
        if apps is None or not any(item in apps for item in needles):
            continue
        block = _extract_instruction(text)
        if block:
            parts.append(block)
    return "\n".join(parts)


def lint_env(diff_text: str, patch_texts: list[tuple[str, str]] | None = None) -> list[str]:
    """Hard reject for an env diff or the body of an env/*.patch.

    Principle 7: a task id, instruction text, a task-specific literal, or a
    grader string is a reject. ``patch_texts`` is ``(path, full file text)``.
    """
    reasons: list[str] = []
    added: list[tuple[str, str]] = []
    path: str | None = None
    for raw in (diff_text or "").splitlines():
        if raw.startswith("+++ b/"):
            path = raw[6:]
            continue
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        if not path or not path.startswith("env/"):
            continue
        added.append((path, raw[1:]))
    blobs: list[tuple[str, str]] = []
    if added:
        by_path: dict[str, list[str]] = {}
        for item_path, line in added:
            by_path.setdefault(item_path, []).append(line)
            reasons.extend(_env_line_hits(item_path, line))
        for item_path, lines in by_path.items():
            blobs.append((item_path, "\n".join(lines)))
    for item_path, text in patch_texts or []:
        for line in text.splitlines():
            reasons.extend(_env_line_hits(item_path, line))
        blobs.append((item_path, text))
    spans = _task_specific_spans()
    for item_path, blob in blobs:
        reasons.extend(_env_blob_hits(item_path, blob, spans))
    return _dedupe(reasons)


def _env_line_hits(path: str, line: str) -> list[str]:
    hit = _CODE_GRADER_RE.search(line)
    if hit:
        return [f"{path}: grader string {hit.group(0)!r} in {line.strip()[:160]!r}"]
    if task_id_hit(line):
        return [f"{path}: names a task id in {line.strip()[:160]!r}"]
    return []


def _env_blob_hits(path: str, blob: str, spans: tuple[tuple[str, str], ...]) -> list[str]:
    reasons: list[str] = []
    seen: set[str] = set()
    flat = " ".join(blob.split())
    for kind, span in spans:
        if not span or span not in flat or kind in seen:
            continue
        seen.add(kind)
        reasons.append(f"{path}: {kind} {span[:80]!r}")
    return reasons


#: L5: what of ANY task's instruction may not appear in a SKILL.md or a harness/env edit.
SPAN_SENTENCE_MIN = 48
SPAN_LITERAL_MIN = 12
SPAN_FILE_EXTS = ("png", "pdf", "docx", "xlsx", "csv", "txt", "pptx", "html", "json", "zip")


def _task_specific_spans() -> tuple[tuple[str, str], ...]:
    """Instruction sentences, quoted task literals, urls, and file names."""
    if not _TREE.is_dir():
        return ()
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(_TREE.glob("task_*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        instruction = _extract_instruction(text)
        if not instruction:
            continue
        flat = " ".join(instruction.split())
        for sentence in re.split(r"(?<=[.!?])\s+", flat):
            sentence = sentence.strip().strip("'\"")
            if len(sentence) >= SPAN_SENTENCE_MIN:
                _add_span(found, seen, "instruction text", sentence[:160])
        for quote in _QUOTED_RE.findall(instruction):
            if len(quote) >= SPAN_LITERAL_MIN:
                _add_span(found, seen, "task-specific literal", quote)
        for url in re.findall(r"https?://[^\s'\"<>]+", instruction):
            _add_span(found, seen, "task-specific literal", url)
        for name in re.findall(
            r"[\w.-]+\.(?:" + "|".join(SPAN_FILE_EXTS) + ")",
            instruction,
            flags=re.IGNORECASE,
        ):
            _add_span(found, seen, "task-specific literal", name)
    return tuple(found)


def _add_span(
    found: list[tuple[str, str]],
    seen: set[tuple[str, str]],
    kind: str,
    span: str,
) -> None:
    collapsed = " ".join(span.split())
    if len(collapsed) < SPAN_LITERAL_MIN or not any(ch.isalnum() for ch in collapsed):
        return
    key = (kind, collapsed)
    if key in seen:
        return
    seen.add(key)
    found.append(key)


def _dedupe(reasons: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            out.append(reason)
    return out


def _tasks_instruction_blob(task_ids) -> str:
    """Instructions of the named tasks, and only those."""
    if not _TREE.is_dir():
        return ""
    parts: list[str] = []
    for task in task_ids or []:
        path = _TREE / f"task_{task}.py"
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        block = _extract_instruction(text)
        if block:
            parts.append(block)
    return "\n".join(parts)


def warn_skill_anchors(diff_text: str, claimed_tasks: list[str] | None = None) -> list[str]:
    """Names, addresses, and numbers in a new skill that no task instruction uses.

    A warning only. The caller must not reject the diff for these.
    """
    if not diff_text or not diff_text.strip():
        return []
    path: str | None = None
    added: dict[str, list[str]] = {}
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            path = raw[6:]
            continue
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        if not path or not path.startswith("memory/") or not path.endswith("/SKILL.md"):
            continue
        app = path.split("/")[1]
        added.setdefault(app, []).append(raw[1:])
    warnings: list[str] = []
    for app, lines in added.items():
        if claimed_tasks is not None:
            blob = _tasks_instruction_blob(claimed_tasks)
        else:
            blob = _instruction_blob(app)
        body = "\n".join(lines)
        spans: list[str] = []
        for phrase in _PROPER_RE.findall(body):
            words = phrase.split()
            while words and words[0] in _LEAD_WORDS:
                words = words[1:]
            if len(words) >= 2:
                spans.append(" ".join(words))
        spans.extend(_ADDRESS_RE.findall(body))
        for line in lines:
            stripped = line.lstrip()
            if re.match(r"\d+[.)]\s", stripped):
                stripped = re.sub(r"^\d+[.)]\s*", "", stripped)
            spans.extend(_NUMBER_RE.findall(stripped))
        seen: set[str] = set()
        for span in spans:
            token = span.strip()
            if not token or token in seen:
                continue
            seen.add(token)
            if token not in blob:
                continue
            warnings.append(f"memory/{app}/SKILL.md: {token}")
    return warnings



def _is_disclosure_line(line: str) -> bool:
    """Front matter that records traces the skill was given, not skill prose."""
    text = line.strip()
    return text == "---" or text.lower().startswith("disclosure:")


_TRACE_PATH_RE = re.compile(r"(/[^\s\"'`<>]+?(?:traj\.jsonl|trace\.md))")


def traces_from_prompt(prompt_text: str) -> list[tuple[str, str]]:
    """(task id, trace path) for every trace path written into a prompt."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in _TRACE_PATH_RE.findall(prompt_text or ""):
        if path in seen:
            continue
        seen.add(path)
        task = Path(path).parent.name.split("__s", 1)[0]
        found.append((task, path))
    return found


def traces_from_jobs(job_dirs, tasks: list[str]) -> list[tuple[str, str]]:
    """Traj files sitting next to a result for one of ``tasks``."""
    wanted = {str(task) for task in tasks}
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for job in job_dirs or []:
        root = Path(job)
        if not root.is_dir():
            continue
        for result in root.rglob("result.txt"):
            if "/tasks/" not in result.as_posix():
                continue
            base = result.parent.name.split("__s", 1)[0]
            if wanted and base not in wanted:
                continue
            traj = result.parent / "traj.jsonl"
            if not traj.is_file():
                continue
            path = str(traj)
            if path in seen:
                continue
            seen.add(path)
            found.append((base, path))
    return found


def merge_traces(*groups: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for group in groups:
        for task, path in group:
            if path in seen:
                continue
            seen.add(path)
            out.append((str(task), str(path)))
    out.sort(key=lambda item: (item[0], item[1]))
    return out


def disclosure_line(records: list[tuple[str, str]]) -> str:
    """One disclosure line: ``task path; task path``."""
    return "; ".join(f"{task} {path}" for task, path in records)


def with_disclosure_front_matter(text: str, line: str) -> str:
    """Put ``line`` in YAML front matter. A second call does not duplicate it."""
    body = line.strip()
    if not body:
        return text
    entry = body if body.lower().startswith("disclosure:") else f"disclosure: {body}"
    if entry in text:
        return text
    if text.startswith("---\n"):
        rest = text[4:]
        end = rest.find("\n---")
        if end != -1:
            return "---\n" + entry + "\n" + rest
    return f"---\n{entry}\n---\n\n" + text


_TASK_CLASS = _TREE


def related_apps(task_id: str, root: Path | None = None) -> list[str]:
    """App names from a task file's related_apps assignment."""
    base = root or _TASK_CLASS
    path = Path(base) / f"task_{task_id}.py"
    try:
        body = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    apps = _related_apps_body(body)
    if apps is None:
        return []
    return re.findall(r"['\"]([^'\"]+)['\"]", apps)


def claimed_apps_block(tasks: list[str], root: Path | None = None) -> str:
    """One line per claimed task, from that task file's related_apps only."""
    lines = ["Related apps (task metadata, the memory/<app> folder for that task):"]
    for task in tasks:
        apps = related_apps(str(task), root)
        shown = ", ".join(apps) if apps else "(none)"
        lines.append(f"- {task}: {shown}")
    return "\n".join(lines)


def missing_skill_coverage(
    claimed_apps: dict[str, list[str]],
    present: set[str],
    memory_dir: Path | None = None,
) -> list[tuple[str, list[str]]]:
    """Claimed tasks with no SKILL.md in a resolved dir, the literal token, or multi_apps."""
    multi = any(len([item for item in apps if str(item)]) > 1 for apps in claimed_apps.values())
    missing: list[tuple[str, list[str]]] = []
    for task, apps in claimed_apps.items():
        names = task_skill_dirs(list(apps), multi=multi, memory_dir=memory_dir)
        if names and not any(name in present for name in names):
            missing.append((str(task), names))
    return missing


def format_missing_skills(missing: list[tuple[str, list[str]]]) -> str:
    lines = [
        "Skill lane check failed. Every claimed task needs memory/<app>/SKILL.md",
        "for at least one of its related apps. Missing:",
    ]
    for task, apps in missing:
        lines.append(f"- {task}: {', '.join(apps)}")
    lines.append("Do not put task ids or run paths in SKILL.md.")
    return "\n".join(lines)


import json

# The failing-trace block cites a path. It does not copy step text, and it
# applies no per-trace char cap, step cap, or total block cap.
# Per failing sample the prompt keeps about this many characters. The block
# stops at the hard cap. Two failing samples per claimed task. The verbatim
# tail is the last 15 steps; the action list still names every step.
# Thoughts are shortened last and never below 160 characters.
FAILING_TRACE_CHAR_CAP = 12000
FAILING_TRACE_VERBATIM_STEPS = 15
FAILING_TRACE_BLOCK_CAP = 80000
TEACHER_BLOCK_CAP = 40000      # its own budget; never taken from the failing block's 80000
#: R49: teachers per shared app (distinct tasks).
TEACHERS_PER_APP = 3
FAILING_TRACE_SAMPLES_PER_TASK = 2
_PASS_ABOVE = 0.99

_CALL_RE = re.compile(
    r"pyautogui\.(click|doubleClick|rightClick|middleClick|moveTo|dragTo|scroll|"
    r"typewrite|write|hotkey|press|keyDown|keyUp)\((.{0,120}?)\)",
    re.S,
)
_BASH_RE = re.compile(r"""bash\(\s*["']([^"']{0,80})""")
_CODE_RE = re.compile(r"<code>(.*?)</code>", re.S | re.I)


def _one_line(text: str, limit: int = 80) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."


def _thought_text(step: dict) -> str:
    response = step.get("response")
    if not isinstance(response, str):
        response = ""
    without = _CODE_RE.sub(" ", response)
    return " ".join(without.split())


def _text_of(value) -> str:
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())
    if isinstance(value, dict):
        for inner in ("stdout", "output", "summary", "observation"):
            raw = value.get(inner)
            if isinstance(raw, str) and raw.strip():
                return " ".join(raw.split())
    return ""


def _observation_text(step: dict) -> str:
    for key in ("action_result", "observation"):
        found = _text_of(step.get(key))
        if found:
            return found
    info = step.get("info")
    if isinstance(info, dict):
        for key in ("observation", "stdout"):
            found = _text_of(info.get(key))
            if found:
                return found
    return ""


def _input_view(value) -> str:
    """Abbreviate a vanilla ``input`` object. Command and path, not the payload."""
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return _one_line(value, 80)
    if not isinstance(value, dict):
        return _one_line(str(value), 80)
    command = value.get("command")
    path = value.get("path") or value.get("file_path")
    if command not in (None, "") and path not in (None, ""):
        return _one_line(f"{command} {path}", 80)
    if command not in (None, ""):
        return _one_line(str(command), 80)
    if value.get("reason") not in (None, ""):
        return _one_line(str(value["reason"]), 80)
    items = value.get("items")
    if isinstance(items, list) and items:
        first = items[0]
        text = first.get("text") if isinstance(first, dict) else str(first)
        return _one_line(str(text), 80)
    return _one_line(json.dumps(value, default=str), 80)


def _action_fields(action: dict) -> str:
    """command/code/args/input, capped at 160 characters."""
    parts: list[str] = []

    def take(value) -> None:
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
        elif isinstance(value, (dict, list)) and value:
            parts.append(json.dumps(value, default=str))

    for key in ("command", "code", "args"):
        take(action.get(key))
    raw_input = action.get("input")
    if isinstance(raw_input, str):
        take(raw_input)
    elif isinstance(raw_input, dict):
        for key in ("command", "code", "args", "prompt", "path", "file_path"):
            take(raw_input.get(key))
        if not parts:
            take(_input_view(raw_input))
    return _one_line(" ".join(parts), 160)


def _action_view(step: dict) -> tuple[str, str, str]:
    """Return action type, abbreviated target, and a one-line action."""
    action = step.get("action")
    response = step.get("response") if isinstance(step.get("response"), str) else ""
    if isinstance(action, dict):
        kind = str(
            action.get("action_type")
            or action.get("type")
            or action.get("name")
            or "action"
        )
        bits = []
        for key in ("x", "y", "text", "key", "button", "answer"):
            if key in action and action[key] not in (None, ""):
                bits.append(f"{key}={action[key]}")
        raw = action.get("raw_response")
        target = " ".join(bits) or _action_fields(action)
        if not target:
            target = _input_view(action.get("input"))
        if not target:
            target = _one_line(str(raw or ""), 160)
        if raw:
            shown = _one_line(str(raw), 160)
        elif target:
            shown = _one_line(f"{kind} {target}", 160)
        else:
            shown = _one_line(kind, 160)
        return kind, target, shown
    text = action if isinstance(action, str) else str(action or "")
    token = text.strip().upper()
    if token in {"DONE", "FAIL", "WAIT"}:
        return token, "", token
    source = _CODE_RE.search(response)
    body = source.group(1) if source else text
    calls = list(_CALL_RE.finditer(body))
    if calls:
        name = calls[-1].group(1)
        args = _one_line(calls[-1].group(2), 60)
        return name, args, f"{name}({args})"
    bash = _BASH_RE.search(body)
    if bash:
        args = _one_line(bash.group(1), 60)
        return "bash", args, f"bash({args})"
    return "code", _one_line(body, 60), _one_line(body, 160)


def _step_index(step: dict, fallback: int) -> int:
    for key in ("step_num", "step"):
        try:
            return int(step.get(key))
        except (TypeError, ValueError):
            continue
    return fallback


def _display_indexes(steps: list[dict]) -> list[int]:
    """Recorded step numbers, or positions when those numbers go backwards.

    Vanilla's closing ``[harness status=done]`` record reuses step index 1.
    Labels and the included window then say ``step 1`` for the terminal record.
    """
    raw = [_step_index(step, i + 1) for i, step in enumerate(steps)]
    for prev, cur in zip(raw, raw[1:]):
        if cur <= prev:
            return [i + 1 for i in range(len(steps))]
    return raw


def _is_terminal(step: dict) -> bool:
    action = step.get("action")
    if isinstance(action, str) and action.strip().upper() in {"DONE", "FAIL"}:
        return True
    if isinstance(action, dict):
        kind = str(action.get("action_type") or "")
        return kind.strip().upper() in {"DONE", "FAIL"}
    return False


def _load_steps(traj: Path) -> list[dict]:
    steps: list[dict] = []
    try:
        text = traj.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return steps
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            steps.append(obj)
    return steps


def _failure_step(steps: list[dict], reward: float | None) -> int | None:
    """Last action before DONE/FAIL, otherwise the last step. None on a pass."""
    if reward is not None and reward > _PASS_ABOVE:
        return None
    if not steps:
        return None
    indexes = _display_indexes(steps)
    last_terminal = None
    for i, step in enumerate(steps):
        if _is_terminal(step):
            last_terminal = i
    if last_terminal is not None and last_terminal > 0:
        return indexes[last_terminal - 1]
    return indexes[-1]


def _balanced_expression(rest: str) -> str:
    """The Python expression at the start of ``rest``, quotes respected."""
    if not rest:
        return ""
    depth = 0
    in_str = ""
    triple = False
    escape = False
    started = False
    i = 0
    while i < len(rest):
        ch = rest[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif triple and rest.startswith(in_str * 3, i):
                in_str = ""
                i += 2
            elif not triple and ch == in_str:
                in_str = ""
        else:
            if ch in "\'\"":
                if rest.startswith(ch * 3, i):
                    in_str = ch
                    triple = True
                    i += 2
                else:
                    in_str = ch
                    triple = False
                started = True
            elif ch == "(":
                depth += 1
                started = True
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return rest[: i + 1]
            elif ch == "\n" and depth == 0 and started:
                return rest[:i].strip()
        i += 1
    return rest if depth == 0 and started else ""



def _static_text(node, env: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                parts.append(_static_text(value.value, env))
        return "".join(parts)
    if isinstance(node, ast.Name):
        return env.get(node.id, "")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _static_text(node.left, env) + _static_text(node.right, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return env.get(node.func.id + "()", "")
    return ""


def _instruction_from_source(source: str) -> str:
    """Class-level instruction assignment. Names resolve to earlier string assignments.

    A call such as _working_hours_instruction() is included only when that
    function's return value is itself static text. The task module is not imported.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    env: dict[str, str] = {}

    def absorb(node: ast.AST, into: dict[str, str]) -> None:
        if not isinstance(node, ast.Assign):
            return
        text = _static_text(node.value, into)
        if not text:
            return
        for target in node.targets:
            if isinstance(target, ast.Name):
                into[target.id] = text

    for node in tree.body:
        absorb(node, env)
    found = ""
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        local = dict(env)
        for stmt in node.body:
            absorb(stmt, local)
            if not isinstance(stmt, ast.Assign):
                continue
            text = _static_text(stmt.value, local)
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "instruction" and text.strip():
                    found = text.strip()
    return found



def blank_instructions(texts: dict[str, str]) -> list[str]:
    """Task ids whose instruction text is empty."""
    return [str(task) for task, text in texts.items() if not str(text or "").strip()]


def _resolved_skill_dirs(tokens: list[str], memory_dir: Path | None = None) -> list[str]:
    """Existing skill dirs from W8's skill_resolve.resolve. runner.py stays W8's."""
    from beagle.benchmarks.osworld_v2.skill_resolve import resolve
    return [str(item) for item in resolve(list(tokens), memory_dir)]


def task_skill_dirs(tokens: list[str], *, multi: bool, memory_dir: Path | None = None) -> list[str]:
    """Resolved dirs, then the literal tokens, then multi_apps when requested."""
    out: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            out.append(name)

    clean = [str(token) for token in tokens if str(token)]
    for name in _resolved_skill_dirs(clean, memory_dir):
        add(name)
    for name in clean:
        add(name)
    if multi:
        add("multi_apps")
    return out


def allowed_skill_dirs(claimed_apps: dict[str, list[str]], memory_dir: Path | None = None) -> list[str]:
    """One allowed folder list for the claimed tasks."""
    multi = any(len([item for item in apps if str(item)]) > 1 for apps in claimed_apps.values())
    out: list[str] = []
    seen: set[str] = set()
    for apps in claimed_apps.values():
        for name in task_skill_dirs(list(apps), multi=False, memory_dir=memory_dir):
            if name not in seen:
                seen.add(name)
                out.append(name)
    if multi and "multi_apps" not in seen:
        out.append("multi_apps")
    return out

def _instruction_value(source: str) -> str:
    """The instruction assignment, including an 8-space closing parenthesis."""
    match = re.search(r"(?m)^[ \t]*instruction\s*=\s*", source)
    if match is None:
        return ""
    expr = _balanced_expression(source[match.end() :])
    if not expr:
        return ""
    try:
        value = ast.literal_eval(expr)
    except (SyntaxError, ValueError):
        return ""
    return value.strip() if isinstance(value, str) else ""


def _instruction_from_json(task_id: str, source: str, base: Path) -> str:
    """The instruction field of the task JSON named by the class, if present."""
    candidates: list[Path] = []
    converted = re.search(r"Converted from\s+(\S+)", source or "")
    if converted:
        rel = converted.group(1)
        candidates.append(base / rel)
        candidates.append(base.parent / rel)
        candidates.append(_OSW_ROOT / rel)
    candidates.append(base / f"{task_id}.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        instruction = data.get("instruction") if isinstance(data, dict) else None
        if isinstance(instruction, str) and instruction.strip():
            return instruction.strip()
    return ""


def _task_instruction(task_id: str, root: Path | None = None) -> str:
    base = Path(root) if root is not None else _TREE
    path = base / f"task_{task_id}.py"
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        source = ""
    got = _instruction_from_source(source) if source else ""
    if not got:
        got = _instruction_value(source) if source else ""
    if got:
        return got
    return _instruction_from_json(task_id, source, base)


def _score_text(reward: float, traj: Path | None) -> str:
    if traj is not None:
        result = traj.parent / "result.txt"
        try:
            token = result.read_text(encoding="utf-8", errors="replace").strip().split()[0]
            if token:
                return token
        except (OSError, IndexError):
            pass
    return str(reward)


def _final_statement(steps: list[dict]) -> str:
    paired = list(enumerate(steps))
    for _i, step in reversed(paired):
        if _is_terminal(step):
            text = _thought_text(step)
            action = step.get("action")
            if not text and isinstance(action, dict):
                text = " ".join(str(action.get("raw_response") or "").split())
            if text:
                return text
    for _i, step in reversed(paired):
        text = _thought_text(step)
        if text:
            return text
    return ""


def _compose_sample(
    task: str,
    sample: str,
    score: str,
    instruction: str,
    steps: list[dict],
    *,
    thought_cap: int,
    action_cap: int,
    obs_cap: int,
    instr_cap: int,
    final_cap: int,
    target_cap: int,
) -> str:
    indexes = _display_indexes(steps)
    views = [_action_view(step) for step in steps]
    lines = [
        f"#### task {task} sample {sample}",
        "instruction: " + _one_line(instruction, instr_cap),
        "steps:",
    ]
    for index, (kind, target, _shown) in zip(indexes, views):
        lines.append(f"{index} {kind} {_one_line(target, target_cap)}".rstrip())
    lines.append(f"last {FAILING_TRACE_VERBATIM_STEPS} steps:")
    tail = list(zip(indexes, steps, views))[-FAILING_TRACE_VERBATIM_STEPS :]
    for index, step, (kind, target, shown) in tail:
        lines.append(f"step {index}")
        lines.append("thought: " + _one_line(_thought_text(step), thought_cap))
        lines.append("action: " + _one_line(shown or f"{kind} {target}", action_cap))
        observed = _observation_text(step)
        if observed:
            lines.append("observation: " + _one_line(observed, obs_cap))
        else:
            lines.append("observation: (none)")
    lines.append("final: " + _one_line(_final_statement(steps), final_cap))
    lines.append(f"score: {score}")
    return "\n".join(lines)


def _fit_sample(task: str, sample: str, score: str, instruction: str, steps: list[dict],
                char_cap: int = FAILING_TRACE_CHAR_CAP) -> tuple[str, bool]:
    """Shrink observation, then action-list targets, then the final statement, to ``char_cap``.

    Thoughts move last and stop at 160 characters.
    """
    thought_cap, action_cap, obs_cap = 4000, 400, 800
    instr_cap, final_cap, target_cap = 2000, 800, 160
    first = _compose_sample(
        task, sample, score, instruction, steps,
        thought_cap=thought_cap, action_cap=action_cap, obs_cap=obs_cap,
        instr_cap=instr_cap, final_cap=final_cap, target_cap=target_cap,
    )
    trimmed = len(first) > char_cap
    text_out = first
    while len(text_out) > char_cap:
        if obs_cap > 0:
            obs_cap = max(0, obs_cap - 80)
        elif target_cap > 8:
            target_cap = max(8, target_cap - 8)
        elif final_cap > 40:
            final_cap = max(40, final_cap - 80)
        elif thought_cap > 160:
            thought_cap = max(160, thought_cap - 40)
        elif action_cap > 24:
            action_cap = max(24, action_cap - 20)
        elif instr_cap > 80:
            instr_cap = max(80, instr_cap - 40)
        else:
            break
        text_out = _compose_sample(
            task, sample, score, instruction, steps,
            thought_cap=thought_cap, action_cap=action_cap, obs_cap=obs_cap,
            instr_cap=instr_cap, final_cap=final_cap, target_cap=target_cap,
        )
    if len(text_out) > char_cap:
        trimmed = True
        marker = f"\nlast {FAILING_TRACE_VERBATIM_STEPS} steps:\n"
        at = text_out.find(marker)
        score_at = text_out.rfind("\nfinal: ")
        if at != -1 and score_at > at:
            head, tail = text_out[: at + len(marker)], text_out[score_at:]
            room = char_cap - len(head) - len(tail)
            middle = text_out[at + len(marker) : score_at]
            if room < 0:
                text_out = (head + tail)[:char_cap]
            else:
                text_out = head + middle[-room:] + tail
    return text_out, trimmed or len(text_out) < len(first)


def _indexes_in_text(steps: list[dict], text: str) -> list[int]:
    found = []
    for index in _display_indexes(steps):
        if re.search(rf"(?m)^{index} \S", text):
            found.append(index)
    return found


def _verbatim_indexes(text: str) -> list[int]:
    return [int(item) for item in re.findall(r"(?m)^step (\d+)\s*$", text)]


def assemble_failing_traces(
    rows: list[tuple[str, str, float, str]],
    *,
    task_root: Path | None = None,
    instructions: dict[str, str] | None = None,
    task_order: list[str] | None = None,
) -> tuple[str, list[dict]]:
    """Prompt text plus one stats record per failing row, including rows left out.

    ``task_order`` (R49): the order tasks fill the block, e.g. ascending parent mean, so the
    tasks with the most headroom keep both traces when total_block_cap bites. Every row left
    out records ``drop`` (per_task_cap / total_block_cap)."""
    failing = [row for row in rows if row[2] <= _PASS_ABOVE]
    if not failing:
        return "", []
    by_task: dict[str, list[tuple[str, str, float, str]]] = {}
    for task in task_order or []:
        if any(str(row[0]) == str(task) for row in failing):
            by_task.setdefault(str(task), [])
    for row in failing:
        by_task.setdefault(str(row[0]), []).append(row)
    # Round-robin by task, in claimed order: every task's first failing row
    # before any task's second, so the block cap drops second samples first.
    chosen: list[tuple[str, str, float, str]] = []
    if task_order:
        # R49: task by task in the given order (ascending parent mean): the tasks with the most
        # headroom keep both traces when total_block_cap bites.
        for task_rows in by_task.values():
            chosen.extend(task_rows[:FAILING_TRACE_SAMPLES_PER_TASK])
    else:
        for rank in range(FAILING_TRACE_SAMPLES_PER_TASK):
            for task_rows in by_task.values():
                if rank < len(task_rows):
                    chosen.append(task_rows[rank])
    skipped: list[tuple[tuple[str, str, float, str], str]] = [
        (row, "sample_cap")
        for task_rows in by_task.values()
        for row in task_rows[FAILING_TRACE_SAMPLES_PER_TASK:]
    ]
    pieces: list[dict] = []
    rendered: list[str] = []
    texts: dict[tuple[str, str], str] = {}
    header = "\n".join([
        "",
        "### Failing claimed episodes",
        "These samples did not pass. Read the traces. Do not copy task ids or run paths into SKILL.md.",
    ])

    def _joined(parts: list[str]) -> str:
        return header + "\n\n" + "\n\n".join(parts) + "\n"

    for row in chosen:
        task, sample, reward, trace = row
        traj = Path(trace)
        steps = _load_steps(traj) if traj.is_file() else []
        score = _score_text(float(reward), traj if traj.is_file() else None)
        if instructions is not None:
            instruction = str(instructions.get(str(task)) or "")
        else:
            instruction = _task_instruction(task, task_root)
        if steps:
            text, trimmed = _fit_sample(task, sample, score, instruction, steps)
        else:
            text = f"#### task {task} sample {sample}\ntrajectory missing\nscore: {score}"
            trimmed = False
        if len(_joined(rendered + [text])) > FAILING_TRACE_BLOCK_CAP:
            skipped.append((row, "total_block_cap"))
            continue
        rendered.append(text)
        texts[(str(task), str(sample))] = text
        included = _indexes_in_text(steps, text)
        window_ids = _verbatim_indexes(text)
        failure = _failure_step(steps, float(reward))
        if failure is None:
            in_window = "n/a"
        elif failure in window_ids:
            in_window = "yes"
        else:
            in_window = "no"
        window = f"{window_ids[0]}-{window_ids[-1]}" if window_ids else "none"
        pieces.append({
            "task": str(task),
            "sample": str(sample),
            "score": score,
            "traj": str(traj),
            "total_steps": len(steps),
            "steps_included": len(included),
            "chars_included": len(text),
            "included_window": window,
            "cap_hit": "yes per_trace_char_cap" if trimmed else "no",
            "failure_step": failure,
            "failure_step_in_window": in_window,
            "included": True,
            "drop": None,
        })
    for row, reason in skipped:
        task, sample, reward, trace = row
        traj = Path(trace)
        steps = _load_steps(traj) if traj.is_file() else []
        score = _score_text(float(reward), traj if traj.is_file() else None)
        failure = _failure_step(steps, float(reward))
        pieces.append({
            "task": task,
            "sample": sample,
            "score": score,
            "traj": str(traj),
            "total_steps": len(steps),
            "steps_included": 0,
            "chars_included": 0,
            "included_window": "none",
            "cap_hit": f"yes {reason}",
            "failure_step": failure,
            "failure_step_in_window": "no" if failure is not None else "n/a",
            "included": False,
            "drop": {"sample_cap": "per_task_cap"}.get(reason, reason),
        })
    # Selection was round-robin; render and record grouped by task in claimed
    # order (084 s0, 084 s1, 072 s0, ...). Same parts, so the length is unchanged.
    position = {
        (task, str(row[1])): (index, rank)
        for index, (task, task_rows) in enumerate(by_task.items())
        for rank, row in enumerate(task_rows)
    }
    pieces.sort(key=lambda item: position[(str(item["task"]), str(item["sample"]))])
    if not rendered:
        return "", pieces
    grouped = [texts[(str(p["task"]), str(p["sample"]))] for p in pieces if p["included"]]
    return _joined(grouped), pieces


SELF_CONTRAST_HEADER = "### Same task, pass vs fail"
#: R24 caps: the section has its own 40000 budget, 6000 per trace. The failing block's
#: 80000 is separate and unchanged.
SELF_CONTRAST_BLOCK_CAP = 40000
SELF_CONTRAST_TRACE_CHAR_CAP = 6000
_CONTRAST_HEAD_RE = re.compile(
    r"(?m)^#### contrast task (\S+) (PASSED|FAILED) sample (\S+)"
    r"(?: PARTIAL improvement \(score [0-9.]+, parent mean [0-9.]+\))?"
    r"(?: from earlier child \S+ \(not the parent\))?\s*$")


def assemble_self_contrast(
    pairs: list[tuple[tuple[str, str, float, str], tuple[str, str, float, str]]],
    *,
    task_root: Path | None = None,
    instructions: dict[str, str] | None = None,
) -> tuple[str, list[dict]]:
    """R24: one passing and one failing sample of the same claimed task, side by side.

    ``pairs``: one (pass_row, fail_row) per task, in claimed order; rows (task, sample, reward,
    traj[, source_node]). R45: a pass row with a source node came from an earlier child of the
    lineage, and its header says so. Each trace is trimmed by _fit_sample to SELF_CONTRAST_TRACE_CHAR_CAP (6000); the
    section stops at SELF_CONTRAST_BLOCK_CAP (40000). A pair goes in whole or not at all; a pair
    that does not fit is recorded with drop=self_contrast_block_cap.
    """
    header = "\n".join([
        "",
        SELF_CONTRAST_HEADER,
        "The same claimed task, once passed and once failed by the parent. Compare what the passing "
        "run did that the failing run did not. Do not copy task ids or run paths into SKILL.md.",
    ])
    rendered: list[str] = []
    pieces: list[dict] = []

    def joined(parts: list[str]) -> str:
        return header + "\n\n" + "\n\n".join(parts) + "\n"

    for pass_row, fail_row in pairs:
        task = str(pass_row[0])
        if instructions is not None:
            instruction = str(instructions.get(task) or "")
        else:
            instruction = _task_instruction(task, task_root)
        texts: list[str] = []
        records: list[dict] = []
        for row, passed in ((pass_row, True), (fail_row, False)):
            _task, sample, reward, trace = row[:4]
            source_node = row[4] if len(row) > 4 else None
            partial_of = row[5] if len(row) > 5 else None      # R54: the parent mean it beats
            traj = Path(trace)
            steps = _load_steps(traj) if traj.is_file() else []
            score = _score_text(float(reward), traj if traj.is_file() else None)
            if steps:
                text, trimmed = _fit_sample(task, str(sample), score, instruction, steps,
                                            char_cap=SELF_CONTRAST_TRACE_CHAR_CAP)
            else:
                text, trimmed = f"#### task {task} sample {sample}\ntrajectory missing\nscore: {score}", False
            label = "PASSED" if passed else "FAILED"
            head = f"#### contrast task {task} {label} sample {sample}"
            if partial_of is not None:
                head += f" PARTIAL improvement (score {float(reward):.2f}, parent mean {float(partial_of):.2f})"
            if source_node:
                head += f" from earlier child {source_node} (not the parent)"
            text = re.sub(r"\A#### task \S+ sample \S+", lambda _m: head, text)
            texts.append(text)
            records.append({
                "task": task, "sample": str(sample), "score": score, "traj": str(traj),
                "passed": passed, "total_steps": len(steps), "chars_included": len(text),
                "cap_hit": "yes per_trace_char_cap" if trimmed else "no", "included": True,
                "drop": None, "source": f"child:{source_node}" if source_node else "parent",
                "partial": partial_of is not None,
            })
        if len(joined(rendered + texts)) > SELF_CONTRAST_BLOCK_CAP:
            for record in records:
                record.update(included=False, chars_included=0, drop="self_contrast_block_cap")
        else:
            rendered.extend(texts)
        pieces.extend(records)
    return (joined(rendered) if rendered else ""), pieces


def contrast_headers(text: str) -> list[tuple[str, str, bool]]:
    """(task, sample, passed) headers in the self-contrast section, in order."""
    at = (text or "").find(SELF_CONTRAST_HEADER)
    if at < 0:
        return []
    section = text[at:]
    nxt = section.find("\n### ", len(SELF_CONTRAST_HEADER))
    if nxt >= 0:
        section = section[:nxt]
    return [(t, s, label == "PASSED") for t, label, s in _CONTRAST_HEAD_RE.findall(section)]


def assert_contrast_headers(text: str, pieces: list[dict]) -> None:
    included = [(str(p["task"]), str(p["sample"]), bool(p["passed"])) for p in pieces if p.get("included")]
    headers = contrast_headers(text)
    if headers != included:
        raise AssertionError(f"self-contrast stats/prompt mismatch: {headers} != {included}")


def selection_headers(text: str) -> list[tuple[str, str]]:
    """(task, sample) headers in the failing block, in order."""
    marker = "### Failing claimed episodes"
    section = text or ""
    at = section.find(marker)
    if at < 0:
        return []
    section = section[at:]
    nxt = section.find("\n### ", len(marker))
    if nxt >= 0:
        section = section[:nxt]
    return re.findall(r"(?m)^#### task (\S+) sample (\S+)\s*$", section)


def included_samples(pieces: list[dict]) -> list[tuple[str, str]]:
    return [
        (str(item["task"]), str(item["sample"]))
        for item in pieces
        if item.get("included")
    ]


def assert_headers(text: str, pieces: list[dict]) -> None:
    """Included sample headers in the block equal the selection, in order."""
    headers = selection_headers(text)
    included = included_samples(pieces)
    if headers != included:
        raise AssertionError(f"stats/prompt sample mismatch: {headers} != {included}")


def format_trace_stats(text: str, pieces: list[dict], *, prompt_bytes: int = 0, usage: dict | None = None, teacher_tasks: list[str] | None = None, contrast_text: str = "", contrast_pieces: list[dict] | None = None, contrast_no_pair: dict[str, str] | None = None) -> str:
    """Stats for the same selection that rendered ``text``. Included headers must match.

    ``contrast_text``/``contrast_pieces``: the R24 self-contrast section, checked the same way.
    """
    assert_headers(text, pieces)
    contrast_pieces = list(contrast_pieces or [])
    assert_contrast_headers(contrast_text, contrast_pieces)
    usage = usage or {}
    if teacher_tasks is None:
        teacher_tasks = re.findall(r"#### teacher \S+ task (\S+)", text or "")
    lines = [
        f"per_trace_char_cap={FAILING_TRACE_CHAR_CAP}",
        f"verbatim_steps={FAILING_TRACE_VERBATIM_STEPS}",
        f"total_block_cap={FAILING_TRACE_BLOCK_CAP}",
        f"failing_samples_per_task={FAILING_TRACE_SAMPLES_PER_TASK}",
        f"teacher_block_cap={TEACHER_BLOCK_CAP}",
        "teacher_tasks=" + (",".join(teacher_tasks) if teacher_tasks else "none"),
        "",
    ]
    if not pieces:
        lines.append("samples=none")
    for item in pieces:
        lines.append("\n".join([
            f"task={item['task']} sample={item['sample']} score={item['score']} traj={item['traj']}",
            f"total_steps={item['total_steps']}",
            f"steps_included={item['steps_included']}",
            f"chars_included={item['chars_included']}",
            f"included_window={item['included_window']}",
            f"cap_hit={item['cap_hit']}",
            f"failure_step={item['failure_step'] if item['failure_step'] is not None else 'none'}",
            f"failure_step_in_window={item['failure_step_in_window']}",
            f"drop={item.get('drop') or ('none' if item.get('included') else 'unrecorded')}",
            "included=yes" if item.get("included") else          # R68 item 4: every "no" says why
            f"included=no reason={item.get('drop') or 'unrecorded'}",
        ]))
    if contrast_pieces:
        lines.extend([
            "",
            f"self_contrast_trace_char_cap={SELF_CONTRAST_TRACE_CHAR_CAP}",
            f"self_contrast_block_cap={SELF_CONTRAST_BLOCK_CAP}",
        ])
    for item in contrast_pieces:
        lines.append(
            f"self_contrast task={item['task']} sample={item['sample']} "
            f"passed={'yes' if item['passed'] else 'no'} source={item.get('source') or 'parent'} "
            f"score={item['score']} traj={item['traj']} "
            f"total_steps={item['total_steps']} chars_included={item['chars_included']} "
            f"cap_hit={item['cap_hit']} drop={item.get('drop') or 'none'} "
            + ("included=yes" if item.get("included") else f"included=no reason={item.get('drop') or 'unrecorded'}")
        )
    for task, why in sorted((contrast_no_pair or {}).items()):               # R68 item 3
        lines.append(f"self_contrast task={task} no_pair reason={why}")
    lines.extend([
        "",
        f"analyze_prompt_bytes={prompt_bytes}",
        f"analyze_input_tokens={usage.get('inputTokens', 'none')}",
    ])
    return "\n".join(lines) + "\n"


def format_failing_traces(
    rows: list[tuple[str, str, float, str]],
    *,
    task_root: Path | None = None,
    instructions: dict[str, str] | None = None,
) -> str:
    """Prompt block for claimed samples that did not pass. Passes are omitted.

    Up to two failing samples per task. Each sample carries the instruction,
    one action line per step, the last 12 steps, the agent's final statement,
    and the score. Grader logs are not read.
    """
    text, _pieces = assemble_failing_traces(rows, task_root=task_root, instructions=instructions)
    return text


def _sample_rows(job_dirs, tasks, prompt: str, *, not_after: float | None):
    wanted = {str(task) for task in tasks}
    found: list[tuple[str, str, str, float | None, Path]] = []
    seen: set[str] = set()
    for job in job_dirs or []:
        root = Path(job)
        if not root.is_dir():
            continue
        for result in root.rglob("result.txt"):
            if "/tasks/" not in result.as_posix():
                continue
            if not_after is not None:
                try:
                    if result.stat().st_mtime > not_after:
                        continue
                except OSError:
                    continue
            base = result.parent.name.split("__s", 1)[0]
            if wanted and base not in wanted:
                continue
            traj = result.parent / "traj.jsonl"
            if not traj.is_file() or str(traj) in seen:
                continue
            seen.add(str(traj))
            raw = "missing"
            reward = None
            try:
                raw = result.read_text(encoding="utf-8", errors="replace").strip().split()[0]
                reward = float(raw)
            except (OSError, ValueError, IndexError):
                raw = raw or "missing"
            found.append((base, result.parent.name, raw or "missing", reward, traj))
    found.sort(key=lambda item: (item[0], item[1], str(item[4])))
    return found



_STEP_HEAD_RE = re.compile(r"(?m)^## step (\d+)\s*$")


def _task_key(task: str) -> str:
    text_id = str(task).strip()
    return text_id.zfill(3) if text_id.isdigit() else text_id


def parse_teacher_trace(text: str) -> tuple[str, list[dict]]:
    """Steps of a corpus trace.md: thought, action, observation. No grader log."""
    instruction = ""
    match = re.search(r"^instruction:\s*(.*?)(?=\n## step |\Z)", text, re.S | re.M)
    if match:
        instruction = " ".join(match.group(1).split())
    parts = _STEP_HEAD_RE.split(text)
    steps: list[dict] = []
    pairs = parts[1:]
    for num, body in zip(pairs[0::2], pairs[1::2]):
        thought = ""
        thought_match = re.search(
            r"> \[thinking\]\s*(.*?)(?=\n```|\nobservation:|\Z)", body, re.S,
        )
        if thought_match:
            thought = " ".join(thought_match.group(1).split())
        fence = re.search(r"```(?:\w+)?\n(.*?)```", body, re.S)
        action_text = fence.group(1).strip() if fence else ""
        obs = ""
        obs_match = re.search(r"^observation:\s*(.*?)(?=\n## |\Z)", body, re.S | re.M)
        if obs_match:
            obs = " ".join(obs_match.group(1).split())
        action: object = action_text or "code"
        if action_text.startswith("{"):
            try:
                obj = json.loads(action_text)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and obj.get("tool"):
                args = obj.get("args")
                action = {
                    "action_type": str(obj.get("tool")),
                    "text": json.dumps(args, default=str)[:400] if args else "",
                }
        steps.append({
            "step_num": int(num),
            "response": thought,
            "action": action,
            "action_result": obs,
        })
    return instruction, steps


def select_skill_teachers(claimed, rows, *, task_root: Path | None = None, self_only: bool = True,
                          exclude=()):
    """Best passing trace per shared app, never a claimed task's own pass.

    ``exclude``: tasks this node may not see as teachers, its lineage's HELDOUT.json (R27).
    Applied here, at use time; the harvested index itself excludes nothing.
    """
    claimed_ids = {_task_key(task) for task in claimed}
    excluded_ids = {_task_key(task) for task in exclude or ()}
    # "harvest": an episode of our own evolvee, harvested after an eval job (R26).
    self_harnesses = {"harvest"}
    apps_of: dict[str, set[str]] = {}

    def apps(task: str) -> set[str]:
        if task not in apps_of:
            apps_of[task] = set(related_apps(task, task_root))
        return apps_of[task]

    claimed_apps: set[str] = set()
    for task in claimed_ids:
        claimed_apps |= apps(task)
    best: dict[str, tuple] = {}
    for row in rows:
        task, harness, score, path = row[0], row[1], float(row[2]), row[3]
        task = _task_key(task)
        if task in claimed_ids or task in excluded_ids or score <= _PASS_ABOVE:
            continue
        if self_only and str(harness).strip().lower() not in self_harnesses:
            continue
        if not (apps(task) & claimed_apps):
            continue
        rank = (score, str(harness).strip().lower() in self_harnesses, str(harness))
        prev = best.get(task)
        if prev is None or rank > prev[0]:
            best[task] = (rank, (task, harness, score, path))
    # R49: up to TEACHERS_PER_APP distinct tasks per shared app, best score first, ties by task
    # id ascending (not by harness name). A task chosen for one app is not repeated for another.
    chosen = []
    seen: set[str] = set()
    for app in sorted(claimed_apps):
        pool = sorted((item for task, item in best.items() if app in apps(task)),
                      key=lambda item: (-item[1][2], item[1][0]))
        taken = 0
        for _rank, row in pool:
            if taken >= TEACHERS_PER_APP:
                break
            if row[0] in seen:
                continue
            seen.add(row[0])
            chosen.append(row)
            taken += 1
    return chosen


def render_skill_teacher_block(claimed, rows, *, task_root: Path | None = None, self_only: bool = True, instructions: dict | None = None, exclude=()):
    """Compressed same-app teachers. The whole block stops at 40000 characters."""
    chosen = select_skill_teachers(claimed, rows, task_root=task_root, self_only=self_only, exclude=exclude)
    header = "\n".join([
        "",
        "### Same-app teacher episodes",
        "Passing episodes of other tasks that use the same app. Not a solution of a claimed task.",
    ])
    parts: list[str] = []
    ids: list[str] = []
    for task, harness, score, path in chosen:
        trace_path = Path(path)
        if not trace_path.is_file():
            continue
        try:
            if trace_path.suffix == ".jsonl":
                steps = _load_steps(trace_path)      # a harvested traj.jsonl (R26)
            else:
                _from_trace, steps = parse_teacher_trace(
                    trace_path.read_text(encoding="utf-8", errors="replace"),
                )
            if instructions is not None:
                instruction = str(instructions.get(str(task)) or "")
            else:
                instruction = _task_instruction(task, task_root)
        except (OSError, ValueError):
            continue
        if not steps:
            continue
        body, _trimmed = _fit_sample(task, "teacher", str(score), instruction, steps)
        piece = f"#### teacher {harness} task {task} score {score}\n{body}"
        candidate = header + "\n\n" + "\n\n".join(parts + [piece]) + "\n"
        if len(candidate) > TEACHER_BLOCK_CAP:
            break
        parts.append(piece)
        ids.append(task)
    if not parts:
        return "", []
    return header + "\n\n" + "\n\n".join(parts) + "\n", ids


def render_trace_stats(
    prompt: str,
    job_dirs,
    tasks,
    *,
    prompt_bytes: int,
    usage: dict | None = None,
    not_after: float | None = None,
    teacher_tasks: list[str] | None = None,
) -> str:
    """Per claimed sample: steps in the file, steps in the prompt, caps, failure index."""
    usage = usage or {}
    rows = _sample_rows(job_dirs, tasks, prompt or "", not_after=not_after)
    failing = [
        (task, sample, reward if reward is not None else 0.0, str(traj))
        for task, sample, _raw, reward, traj in rows
        if reward is None or reward <= _PASS_ABOVE
    ]
    _text, pieces = assemble_failing_traces(failing)
    by_traj = {item["traj"]: item for item in pieces}
    if teacher_tasks is None:
        teacher_tasks = re.findall(r"#### teacher \S+ task (\S+)", prompt or "")
    teacher_line = "teacher_tasks=" + (",".join(teacher_tasks) if teacher_tasks else "none")
    lines = [
        f"per_trace_char_cap={FAILING_TRACE_CHAR_CAP}",
        f"verbatim_steps={FAILING_TRACE_VERBATIM_STEPS}",
        f"total_block_cap={FAILING_TRACE_BLOCK_CAP}",
        f"failing_samples_per_task={FAILING_TRACE_SAMPLES_PER_TASK}",
        f"teacher_block_cap={TEACHER_BLOCK_CAP}",
        teacher_line,
        "",
    ]
    if not rows:
        lines.append("samples=none")
    for task, sample, raw, reward, traj in rows:
        item = by_traj.get(str(traj))
        if item is None:
            failure = _failure_step(_load_steps(traj), reward)
            lines.append("\n".join([
                f"task={task} sample={sample} score={raw} traj={traj}",
                f"total_steps={len(_load_steps(traj))}",
                "steps_included=0",
                "chars_included=0",
                "included_window=none",
                "cap_hit=no",
                f"failure_step={failure if failure is not None else 'none'}",
                "failure_step_in_window=n/a" if failure is None else "failure_step_in_window=no",
            ]))
            continue
        lines.append("\n".join([
            f"task={task} sample={sample} score={item['score']} traj={traj}",
            f"total_steps={item['total_steps']}",
            f"steps_included={item['steps_included']}",
            f"chars_included={item['chars_included']}",
            f"included_window={item['included_window']}",
            f"cap_hit={item['cap_hit']}",
            f"failure_step={item['failure_step'] if item['failure_step'] is not None else 'none'}",
            f"failure_step_in_window={item['failure_step_in_window']}",
        ]))
    tokens = usage.get("inputTokens", usage.get("input_tokens"))
    token_text = "none" if tokens is None else str(int(tokens))
    lines.append(
        f"analyze_prompt_bytes={int(prompt_bytes)}\n"
        f"analyze_input_tokens={token_text}"
    )
    return "\n\n".join(lines) + "\n"


# --- R17: SKILL.md text copied from a claimed instruction, and host paths ------------------
#: Dropped before n-grams are formed.
_STOP_WORDS = frozenset("""
a an the and or but nor of to in on at by for from with without into onto over under as is are
was were be been being it its this that these those there here then than so if when while do does
did done has have had having can could should would will shall may might must not no yes all any
each every some such only also just very more most other same your you yours our we us they them
their he she his her i me my which who whom whose what where why how up down out off again once
per via one two three four five six seven eight nine ten
""".split())   # number words and "per" count as function words (R27: "one dated reminder" is 2 words)
#: Generic UI words. An n-gram made only of these is not a copy.
_GENERIC_WORDS = frozenset("""
open close save click double right left select choose type enter press menu file files folder
button tab tabs window dialog page pages new name named rename copy paste cut delete remove add
create edit set change view show hide find search go back next previous first last top bottom
item items list option options settings setting text field box check uncheck toggle scroll drag
drop move use using make keep app application document documents link links screen screenshot
desktop browser icon bar toolbar sidebar panel section row column cell value values current
default ok cancel apply confirm yes done start end run wait load reload refresh download
downloads upload export import format insert key keyboard shortcut mouse
""".split())
_PLACEHOLDER_RE = re.compile(r"<[^<>\n]{1,80}>")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
#: An absolute host path (two or more segments, or a well-known root) or a ``~/`` path.
_HOST_PATH_RE = re.compile(
    r"(?<![\w:/.~-])(?:~/[^\s`'\"<>)]*|/(?:home|root|tmp|var|etc|usr|opt|mnt|srv|Users)\b[^\s`'\"<>)]*"
    r"|/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+)"
)
COPY_NGRAM_N = 4   # R27: n=4; 2-3 word generic phrases pass


def _content_words(text: str) -> list[list[str]]:
    """Case-folded word runs with stop-words dropped. A placeholder or line break splits a run."""
    runs: list[list[str]] = []
    for line in str(text or "").splitlines():
        for piece in _PLACEHOLDER_RE.split(line):
            words = [w for w in _WORD_RE.findall(piece.lower()) if w not in _STOP_WORDS]
            if words:
                runs.append(words)
    return runs


def _ngrams(runs: list[list[str]], n: int) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for words in runs:
        for i in range(len(words) - n + 1):
            gram = tuple(words[i:i + n])
            if not all(w in _GENERIC_WORDS for w in gram):
                out.add(gram)
    return out


def _skill_added(diff_text: str) -> dict[str, list[str]]:
    """``memory/<app>/SKILL.md`` path -> its added lines in ``diff_text``."""
    added: dict[str, list[str]] = {}
    path: str | None = None
    for raw in (diff_text or "").splitlines():
        if raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else None
            continue
        if raw.startswith(("--- ", "diff ", "@@")) or not raw.startswith("+"):
            continue
        if path and "memory/" in path and path.endswith("SKILL.md"):
            added.setdefault(path, []).append(raw[1:])
    return added


def lint_skill_copy(diff_text: str, instructions: dict[str, str] | None) -> tuple[list[str], list[str]]:
    """(reasons, details) for the SKILL.md lines ``diff_text`` adds.

    Rejects a SKILL.md that shares a word n-gram (n = COPY_NGRAM_N = 4, case-folded, stop-words dropped,
    ``<placeholder>`` spans ignored, not all generic UI words) with a claimed task's
    instruction, and one that holds an absolute or ``~/`` path.

    ``reasons`` name the file only; they go to the run log and layer2. ``details`` carry the
    n-gram and the task id and belong in ``iter_<i>_lint.txt`` only.
    """
    reasons: list[str] = []
    details: list[str] = []
    grams_by_task = {
        str(task): _ngrams(_content_words(text), COPY_NGRAM_N)
        for task, text in (instructions or {}).items() if text and str(text).strip()
    }
    for path, lines in _skill_added(diff_text).items():
        body = "\n".join(lines)
        hits: list[tuple[str, str]] = []
        skill_grams = _ngrams(_content_words(body), COPY_NGRAM_N)
        for task, grams in grams_by_task.items():
            for gram in sorted(skill_grams & grams):
                hits.append((" ".join(gram), task))
        if hits:
            reasons.append(f"{path}: copies claimed instruction text ({len(hits)} n-gram(s))")
            details.extend(f"{path}: n-gram {gram!r} from claimed task {task}" for gram, task in hits)
        host = [m.group(0).rstrip(".,;:!?") for line in lines for m in _HOST_PATH_RE.finditer(_PLACEHOLDER_RE.sub(" ", line))]
        if host:
            reasons.append(f"{path}: absolute or home path ({len(host)})")
            details.extend(f"{path}: path {p!r}" for p in dict.fromkeys(host))
    return reasons, details


# --- R39: the lint rules, rendered into the analyze/implement prompts -------------------------

def _top_alternatives(pattern: str) -> list[str]:
    """Split a regex on its top-level ``|`` (one enclosing group is unwrapped first)."""
    def split(text: str) -> list[str]:
        parts, depth, cur, i = [], 0, "", 0
        while i < len(text):
            ch = text[i]
            if ch == "\\" and i + 1 < len(text):
                cur += text[i:i + 2]
                i += 2
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "|" and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
            i += 1
        parts.append(cur)
        return parts

    parts = split(pattern)
    if len(parts) == 1 and pattern.startswith("(") and pattern.endswith(")"):
        parts = split(pattern[1:-1])
    return parts


def readable_pattern(alt: str) -> str:
    """One regex alternative as words a proposer can read (``\\bgraders?\\b`` -> ``grader(s)``)."""
    s = re.sub(r"\(\?![^)]*\)", "", alt)                   # lookaheads: stated as exemptions
    s = s.replace("\\b", "").replace("\\s*", " ").replace("\\s+", " ")
    s = s.replace("[-_]?", "-").replace("[_-]?", "_").replace("[sd]?", "(s/d)")
    s = re.sub(r"\(([^()|]*)\)\?", r"[\1]", s)              # optional group -> [..]
    s = re.sub(r"(\w)s\?", r"\1(s)", s)                     # plural
    s = re.sub(r"\(([^()]*\|[^()]*)\)", lambda m: m.group(1).replace("|", "/"), s)
    s = s.replace("\\(", "(").replace("\\.", ".").replace(".*", "...")
    return " ".join(s.split())


def _hardcode_pattern() -> str:
    from beagle.algorithms.darwinx.vendor.gate import anti_cheat
    return anti_cheat._HARDCODE_RE.pattern


def lint_rules_block() -> str:
    """The "SKILL.md text rules" prompt section, from the constants the checks use (R39 A)."""
    grader = ", ".join(f"`{readable_pattern(a)}`" for a in _top_alternatives(_MEMORY_RE.pattern))
    run_paths = ", ".join(f"`{readable_pattern(a)}`" for a in _top_alternatives(_RUN_PATH_RE.pattern))
    hardcode = ", ".join(f"`{readable_pattern(a)}`" for a in _top_alternatives(_hardcode_pattern()))
    nouns = ", ".join(CHECKER_TOOL_NOUNS)
    prefixes = " ".join(f"`{p}`" for p in TASK_ID_NUMBER_PREFIXES)
    exts = ", ".join(f".{e}" for e in SPAN_FILE_EXTS)
    return "\n".join([
        "## SKILL.md text rules (a check runs on every SKILL.md you write; one hit rejects the whole iteration)",
        "",
        f"1. No {COPY_NGRAM_N} consecutive content words from any task instruction shown in this prompt, "
        "or from a trace's restatement of a task (an agent thought or plan that repeats what the user asked). "
        "Small words (the, a, is, in, to, of, your, ...) are skipped before counting, so \"the invoice is "
        f"already saved in your downloads\" counts as the {COPY_NGRAM_N} words \"invoice already saved "
        "downloads\". Changing only the small words does not help; describe the step in app-generic words.",
        "2. No absolute or home paths (`/home/...`, `/tmp/...`, any `/a/b` path, `~/...`). Name the place "
        "with a placeholder.",
        "3. Write generic steps. Anything task-specific becomes a `<placeholder>`; text inside `<...>` is "
        "not checked by rules 1 and 2.",
        f"4. No grading words (whole words, any case): {grader}. \"underscore\", \"upgrader\", "
        "\"checkerboard\" and \"rewarding\" are fine. Exemptions: \"checker\" right after a tool noun "
        f"({nouns}: \"run the spell checker\"); `MIN(` / `MAX(` inside a spreadsheet formula (after `=`, "
        "or with a cell range such as `B2:B9` as an argument). Never state or infer how a task is scored.",
        "5. No task ids: a standalone 3-digit number starting with 0 (`0NN`) is rejected. Part of a larger "
        f"number is fine: after {prefixes} or another digit, or followed by `.<digit>` or `%` "
        "(\"0.075\", \"1,000\", \"#000\", \"075%\").",
        f"6. No run paths or run artifacts: {run_paths}.",
        f"7. No literal from ANY OSWorld task, not only the claimed ones: a quoted string, URL or file name "
        f"({exts}) of {SPAN_LITERAL_MIN}+ characters, or an instruction sentence of {SPAN_SENTENCE_MIN}+ "
        "characters. Use a placeholder.",
        f"8. No answer hard-coding words: {hardcode} (\"cheat sheet\" is fine).",
        "9. Never edit `memory/SEEN.json`, `memory/HELDOUT.json` or any `PROVENANCE.json`; the pipeline "
        "writes them.",
    ])


# --- R40: SKILL.md text the parent already holds that breaks a lint rule -----------------------

#: lint reason fragment -> the rule number in lint_rules_block().
_RULE_OF_REASON = (
    ("copies claimed instruction text", 1),
    ("absolute or home path", 2),
    (": matched ", 4),
    ("names a task id", 5),
    ("run path", 6),
    (": instruction text ", 7),
    (": task-specific literal ", 7),
)


def _one_line_diff(path: str, line: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+{line}\n"


def inherited_skill_hits(memory_dir: str | Path, instructions: dict[str, str] | None
                         ) -> list[tuple[str, int, int, str]]:
    """(file, line number, rule, line) for every parent SKILL.md line the lint would reject if
    it were added: ``lint_skill_copy`` against ``instructions`` (the claimed tasks') and
    ``lint_diff``, run on each line as a one-line diff (the same functions, the same rules)."""
    root = Path(memory_dir)
    hits: list[tuple[str, int, int, str]] = []
    for skill in sorted(root.glob("*/SKILL.md")):
        rel = f"memory/{skill.parent.name}/SKILL.md"
        try:
            lines = skill.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            diff = _one_line_diff(rel, line)
            reasons = list(lint_skill_copy(diff, instructions)[0]) + list(lint_diff(diff))
            rules = sorted({rule for reason in reasons for frag, rule in _RULE_OF_REASON
                            if frag in reason})
            for rule in rules or ([0] if reasons else []):
                hits.append((rel, number, rule, line))
    return hits


def inherited_lint_block(hits: list[tuple[str, int, int, str]]) -> str:
    """The prompt lines for :func:`inherited_skill_hits` ("" when there are none)."""
    if not hits:
        return ""
    rules = sorted({rule for _f, _n, rule, _l in hits if rule})
    listed = "\n".join(f"- {f}:{n} (rule {rule if rule else '?'}): {line.strip()}"
                       for f, n, rule, line in hits)
    return (
        f"The current SKILL.md already breaks rule {', '.join(str(r) for r in rules) or '?'} "
        f"in these lines:\n{listed}\n"
        "Rewrite those lines in app-generic words in this iteration; leaving them unchanged is "
        "fine only if you do not edit them."
    )
