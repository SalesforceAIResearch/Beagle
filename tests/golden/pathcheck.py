"""Default-path equivalence: which beagle/ lines the golden replay executes, and which
``vendor/evolve/pipeline.py`` functions it enters, in order.

Shared by the generators (``gen_main_paths.py`` on origin/main 73e112f,
``gen_default_path_allowlist.py`` on the current tree) and the replay tests
(``tests/unit/test_default_path_allowlist.py``, ``tests/unit/test_golden_call_sequence.py``).

A line is identified by a key that survives re-indentation and moves inside a function:
``(file relative to the repo, enclosing function's qualified name, normalised text)``. The text
has comments stripped and whitespace collapsed. Only lines executed inside a function body
count (code objects with ``CO_OPTIMIZED``): module and class bodies run at import time and say
nothing about the path a run takes.
"""
from __future__ import annotations

import ast
import inspect
import io
import logging
import sys
import tempfile
import threading
import tokenize
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from typing import Any, Self

ROOT = Path(__file__).resolve().parents[2]
BEAGLE = ROOT / "beagle"
PIPELINE = BEAGLE / "algorithms" / "darwinx" / "vendor" / "evolve" / "pipeline.py"
GOLDEN_DIR = ROOT / "tests" / "fixtures" / "golden_main"
CALLS_DIR = GOLDEN_DIR / "calls"
MAIN_EXECUTED = GOLDEN_DIR / "default_path_main_executed.json"
ALLOWLIST = GOLDEN_DIR / "default_path_allowlist.json"
PATH_EXPECTED = GOLDEN_DIR / "path_cases.json"

#: Path cases: traced for the call sequence and the executed lines like the golden cases, with
#: their outputs pinned in ``path_cases.json``. ``init`` is the one seam the golden replay does
#: not reach: it builds the pipeline without ``__init__``.
PATH_CASES = [
    {"id": "init_default_campaign", "seam": "init", "inputs": {"benchmark": "swe-rebench"}},
]

#: The ``init`` seam's stub table: the random pipeline id only. The campaign YAML, the sqlite DB,
#: the log and prompt directories and the logger all live under the case's tmp dir, unstubbed.
_STUBBED_INIT = ("tree.new_id",)

Key = tuple[str, str, str]  # (relative file, function qualname, normalised line text)


class Tracer:
    """Collect executed (file, line) pairs under ``beagle/`` and the qualnames of the
    ``pipeline.py`` functions entered (``call`` events, which include generator resumes)."""

    def __init__(self) -> None:
        self.lines: set[tuple[str, int]] = set()
        self.calls: list[str] = []
        self._root = str(BEAGLE) + "/"
        self._pipeline = str(PIPELINE)

    def _global(self, frame: Any, event: str, arg: Any) -> Callable | None:
        code = frame.f_code
        name = code.co_filename
        if not name.startswith(self._root) or not name.endswith(".py"):
            return None
        if name == self._pipeline:
            self.calls.append(code.co_qualname)
        if code.co_flags & inspect.CO_OPTIMIZED:
            return self._local
        return None

    def _local(self, frame: Any, event: str, arg: Any) -> Callable:
        if event == "line":
            self.lines.add((frame.f_code.co_filename, frame.f_lineno))
        return self._local

    def __enter__(self) -> Self:
        self._old = sys.gettrace()
        threading.settrace(self._global)
        sys.settrace(self._global)
        return self

    def __exit__(self, *exc: object) -> None:
        sys.settrace(self._old)
        threading.settrace(None)  # type: ignore[arg-type]


def trace(fn: Callable[[], Any]) -> tuple[Any, Tracer]:
    with Tracer() as t:
        out = fn()
    return out, t


# ── line keys ─────────────────────────────────────────────────────────────────

def _strip_comments(src: str) -> list[str]:
    lines = src.splitlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                lines[row - 1] = lines[row - 1][:col]
    except (tokenize.TokenError, IndentationError):
        pass
    return lines


def _qualnames(src: str) -> list[str]:
    """For every line (1-based index), the qualified name of the innermost enclosing def,
    in ``co_qualname`` style without ``<locals>``; ``<module>`` outside any def."""
    n = src.count("\n") + 2
    names = ["<module>"] * (n + 1)

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{child.name}" if prefix else child.name
                if not isinstance(child, ast.ClassDef):
                    start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                    for i in range(start, (child.end_lineno or child.lineno) + 1):
                        names[i] = q
                walk(child, q)
            else:
                walk(child, prefix)

    walk(ast.parse(src), "")
    return names


def _index(src: str) -> tuple[list[str], list[str]]:
    return _strip_comments(src), _qualnames(src)


@cache
def _file_index(path: str) -> tuple[list[str], list[str]]:
    return _index(Path(path).read_text(encoding="utf-8"))


def norm(text: str) -> str:
    return " ".join(text.split())


def rel(path: str | Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def key_of(path: str, lineno: int) -> Key:
    text, names = _file_index(path)
    return (rel(path), names[lineno], norm(text[lineno - 1]))


def keys(lines: Iterable[tuple[str, int]]) -> set[Key]:
    out: set[Key] = set()
    for path, lineno in lines:
        k = key_of(path, lineno)
        if k[2]:
            out.add(k)
    return out


def source_keys(rel_path: str, src: str) -> set[Key]:
    """Every (function, text) key a source file defines: used to tell a new line from a main
    line that only moved or was re-indented inside its function."""
    text, names = _index(src)
    return {(rel_path, names[i + 1], norm(t)) for i, t in enumerate(text) if norm(t)}


def as_json(ks: Iterable[Key]) -> list[dict[str, str]]:
    return [{"file": f, "function": q, "line": t} for f, q, t in sorted(ks)]


def from_json(rows: Iterable[dict[str, str]]) -> set[Key]:
    return {(r["file"], r["function"], r["line"]) for r in rows}


# ── path cases ────────────────────────────────────────────────────────────────

def init(inp: dict, tmp: Path) -> dict:
    """``SelfEvolvePipeline.__init__`` under default settings, on a campaign YAML that names
    ``inp["benchmark"]`` (the ``benchmark.name`` key the launcher writes). Returns the pipeline
    id, the run.log lines without timestamps, and the directories it created."""
    from tests.golden import harness

    m = harness.modules()
    config = tmp / "campaign.yaml"
    config.write_text(f"benchmark:\n  name: {inp['benchmark']}\n", encoding="utf-8")
    cfg = harness._cfg({})
    cfg.config_path, cfg.reports_root = config, tmp / "reports"
    patched = [("tree", m.tree, "new_id", lambda: "fx-init-pid")]
    assert tuple(f"{label}.{name}" for label, _mod, name, _v in patched) == _STUBBED_INIT
    saved = [(mod, name, getattr(mod, name)) for _label, mod, name, _v in patched]
    for _label, mod, name, value in patched:
        setattr(mod, name, value)
    # A fresh logger: a handler left on it (pytest's log capture adds some) would run
    # _make_logger's removal loop and change the traced lines with the test order.
    logging.getLogger("selfevolve.fx-init-pid").handlers.clear()
    try:
        with harness.case_env():
            p = m.pl.SelfEvolvePipeline(cfg)
    finally:
        for mod, name, value in saved:
            setattr(mod, name, value)
    try:
        for h in p.log.handlers:
            h.flush()
        log = [line.split(" ", 2)[-1] for line in p.run_log_path.read_text().splitlines()]
        return {"pipeline_id": p.pipeline_id, "log": log,
                "dirs": sorted(str(d.relative_to(tmp)) for d in tmp.rglob("*") if d.is_dir())}
    finally:
        p.conn.close()
        for h in list(p.log.handlers):
            h.close()
            p.log.removeHandler(h)


PATH_SEAMS: dict[str, Callable[[dict, Path], dict]] = {"init": init}


def run_path_case(case: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="golden-path-") as d:
        return PATH_SEAMS[case["seam"]](case["inputs"], Path(d))
