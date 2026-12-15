"""Freeze the new lines a default run executes, and write ``docs/path_equivalence.md``.

Run on the current tree (needs the origin/main commit 73e112f in the local git objects):

    .venv/bin/python -B tests/golden/gen_default_path_allowlist.py

Method:

1. Trace the golden replay (every case, ``DARWINX_*`` and ``META_AGENT`` cleared by the harness)
   and origin/main's own test files that are unmodified here, under ``sys.settrace``. Only lines
   executed inside a function body count; module and class bodies run at import time.
2. A traced line is *new* when its key (file, enclosing function, normalised text; see
   ``pathcheck``) does not occur in that file at 73e112f. A main line that only moved or was
   re-indented inside its function keeps its key, so it is not new.
3. Every new line is classified by the rules in :data:`RULES`: (a) a flag or dispatch check,
   (b) an ``EvolveHooks`` default, (c) anything else. A (c) line is a default-path leak: the
   script exits 1 and writes nothing. Otherwise (a) and (b) are written to
   ``tests/fixtures/golden_main/default_path_allowlist.json`` together with the new
   ``pipeline.py`` functions they run (dropped from the call-sequence replay).
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.golden import harness, pathcheck
from tests.golden.gen_main_paths import case_paths

MAIN = "73e112f"
DOC = pathcheck.ROOT / "docs" / "path_equivalence.md"

#: Functions that only decide whether a feature is on (their whole body is the decision).
DISPATCH_FUNCTIONS = {
    "SelfEvolvePipeline.hooks", "SelfEvolvePipeline._hook_on", "SelfEvolvePipeline._lineage_files_on",
    "SelfEvolvePipeline._trace_stats_on", "SelfEvolvePipeline._heldout_check_on",
    "SelfEvolvePipeline._prompt_extras_on", "SelfEvolvePipeline._is_lane_node",
}
#: Resolving the benchmark's hooks when the pipeline is built (``SelfEvolvePipeline.__init__``):
#: the resolver itself, and the __init__ checks on its result and on the lane / sandbox fields.
RESOLVER = "_resolve_evolve_hooks"
INIT = "SelfEvolvePipeline.__init__"
INIT_CHECKS = {"hooks_unresolved", "_resolve_evolve_hooks", "env_rate", "proposer_sandbox"}
#: Older forms of allowed lines that earlier commits of this PR execute under defaults (the tip
#: no longer has them). They stay in the allowlist so every commit passes its own test.
EARLIER_FORMS = [
    # groups 2-3: the resolver called evolve_hooks() before it passed the benchmark block (group 4)
    ("beagle/algorithms/darwinx/vendor/evolve/pipeline.py", "_resolve_evolve_hooks",
     "hooks = benchmark.evolve_hooks()", "a:hook-resolution"),
]
#: origin/main code that only the resolver reaches (the benchmark registry lookup).
RESOLVER_REACHES = ("beagle/registry.py", "beagle/benchmarks/__init__.py", "beagle/benchmarks/registry.py")
#: Load-time validators that read only the new config fields.
VALIDATORS = {"DarwinXConfig._check_gate_flag_dependencies"}
#: Calls of the dispatch functions above.
PREDICATES = {"_hook_on", "_lineage_files_on", "_trace_stats_on", "_heldout_check_on",
              "_prompt_extras_on", "_is_lane_node", "_is_env_node", "_is_code_node"}
#: New optional parameters / record fields whose unset value selects origin/main's path.
PARAMETERS = {"redact", "sandbox", "num_unmeasured", "keep_attempt_logs", "deltas", "overlay",
              "task_id_match"}
#: origin/main's own flag checks, re-chained after a new ``if`` (``if`` became ``elif``).
MAIN_FLAGS = {"_fractional_gate_on"}
DEFAULT_EXITS = {"return False", "return []", 'return ""', "return", "return None"}
HOOK_DEFAULTS = ("beagle/benchmarks/base.py", ("EvolveHooks.", "Benchmark.evolve_hooks"))

RULES = {
    "a:hook-resolution": ("resolving the benchmark's EvolveHooks in __init__: the resolver, the "
                          "checks on its result and on env_rate / proposer_sandbox, and the "
                          "registry lookup it reaches"),
    "a:field": "reads a new config field (or its hparam) before anything else on the line",
    "a:predicate": "calls a dispatch predicate (_hook_on, _lineage_files_on, _is_lane_node, ...)",
    "a:dispatch-fn": "body of a dispatch predicate or the hooks property",
    "a:validator": "load-time validator of the new fields (DarwinXConfig)",
    "a:parameter": "tests a new optional parameter whose unset value keeps origin/main's path",
    "a:main-flag": "origin/main's own flag check, re-chained after a new branch",
    "a:default-exit": "the early return right after a flag check",
    "b:hook-default": "an EvolveHooks default (no-op or identity)",
}


def _git_show(rel: str) -> str:
    try:
        return subprocess.check_output(["git", "show", f"{MAIN}:{rel}"], cwd=pathcheck.ROOT,
                                       text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return ""


def _class_fields(src: str, cls: str) -> set[str]:
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {s.target.id for s in node.body
                    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
    return set()


def new_fields() -> set[str]:
    out: set[str] = set()
    for rel, cls in (("beagle/algorithms/darwinx/config.py", "DarwinXConfig"),
                     ("beagle/algorithms/darwinx/vendor/evolve/pipeline.py", "PipelineConfig")):
        tip = (pathcheck.ROOT / rel).read_text(encoding="utf-8")
        out |= _class_fields(tip, cls) - _class_fields(_git_show(rel), cls)
    return out


def _has(text: str, names: set[str]) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)


def classify(key: pathcheck.Key, fields: set[str], prev: dict[pathcheck.Key, str]) -> str:
    rel, func, text = key
    if func == RESOLVER or (func == INIT and _has(text, INIT_CHECKS)) or rel in RESOLVER_REACHES:
        return "a:hook-resolution"
    if rel == HOOK_DEFAULTS[0] and func.startswith(HOOK_DEFAULTS[1]):
        return "b:hook-default"
    if func in DISPATCH_FUNCTIONS:
        return "a:dispatch-fn"
    if func in VALIDATORS:
        return "a:validator"
    if _has(text, PREDICATES):
        return "a:predicate"
    if _has(text, fields):
        return "a:field"
    if _has(text, PARAMETERS):
        return "a:parameter"
    if _has(text, MAIN_FLAGS):
        return "a:main-flag"
    if text in DEFAULT_EXITS and prev.get(key, "").startswith("a:"):
        return "a:default-exit"
    return "c"


def _previous_code_line(key: pathcheck.Key) -> pathcheck.Key | None:
    """The key of the code line just above ``key``'s first occurrence in its function."""
    rel, func, text = key
    lines, names = pathcheck._file_index(str(pathcheck.ROOT / rel))
    for i, t in enumerate(lines, start=1):
        if names[i] == func and pathcheck.norm(t) == text:
            j = i - 1
            while j > 0 and not pathcheck.norm(lines[j - 1]):
                j -= 1
            return (rel, names[j], pathcheck.norm(lines[j - 1])) if j > 0 else None
    return None


def traced_golden() -> set[tuple[str, int]]:
    """The golden replay and the path cases (``SelfEvolvePipeline.__init__``)."""
    harness.modules()
    lines: set[tuple[str, int]] = set()
    for path in case_paths():
        case = json.loads(path.read_text())
        _, t = pathcheck.trace(lambda case=case: harness.run_case(case))
        lines |= t.lines
    for case in pathcheck.PATH_CASES:
        _, t = pathcheck.trace(lambda case=case: pathcheck.run_path_case(case))
        lines |= t.lines
    return lines


def reached_main_lines(lines: set[tuple[str, int]]) -> set[pathcheck.Key]:
    """origin/main lines the traced cases execute here but did not execute on origin/main: main
    code that only a new call reaches (same key as on main, so ``new_keys`` misses them)."""
    main = pathcheck.from_json(json.loads(pathcheck.MAIN_EXECUTED.read_text()))
    return pathcheck.keys(lines) - main


def upstream_test_files() -> list[str]:
    """origin/main's test files that are unmodified on this tree."""
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", MAIN, "tests"],
                                    cwd=pathcheck.ROOT, text=True).split()
    files = [f for f in files if re.search(r"(^|/)test_[^/]*\.py$", f)]
    changed = set(subprocess.check_output(["git", "diff", "--name-only", MAIN, "--", "tests"],
                                          cwd=pathcheck.ROOT, text=True).split())
    return [f for f in files if f not in changed and (pathcheck.ROOT / f).is_file()]


def traced_upstream(files: list[str]) -> set[tuple[str, int]]:
    import pytest

    class Plugin:
        def __init__(self) -> None:
            self.t = pathcheck.Tracer()

        def pytest_sessionstart(self, session) -> None:
            self.t.__enter__()

        def pytest_sessionfinish(self, session, exitstatus) -> None:
            self.t.__exit__()

    plugin = Plugin()
    rc = pytest.main([*files, "-q", "-p", "no:cacheprovider"], plugins=[plugin])
    if rc != 0:
        raise SystemExit(f"origin/main's test files failed (pytest exit {rc})")
    return plugin.t.lines


def new_keys(lines: set[tuple[str, int]]) -> set[pathcheck.Key]:
    executed = pathcheck.keys(lines)
    out: set[pathcheck.Key] = set()
    for rel in sorted({k[0] for k in executed}):
        main = pathcheck.source_keys(rel, _git_show(rel)) if _git_show(rel) else set()
        out |= {k for k in executed if k[0] == rel and k not in main}
    return out


def main() -> int:
    traced = traced_golden()
    golden = new_keys(traced) | reached_main_lines(traced)
    files = upstream_test_files()
    upstream = new_keys(traced_upstream(files)) - golden
    fields = new_fields()
    allnew = golden | upstream
    cls: dict[pathcheck.Key, str] = {}
    for _ in range(3):                      # default exits depend on the class of the line above
        prev = {k: cls.get(p, "") for k in allnew if (p := _previous_code_line(k)) is not None}
        cls = {k: classify(k, fields, prev) for k in allnew}
    leaks = sorted(k for k, c in cls.items() if c == "c")
    if leaks:
        for k in leaks:
            print("LEAK (c):", " :: ".join(k))
        return 1
    main_funcs = set(pathcheck._qualnames(_git_show(pathcheck.rel(pathcheck.PIPELINE))))
    pipeline_rel = pathcheck.rel(pathcheck.PIPELINE)
    dropped = sorted({f for (r, f, _t) in allnew if r == pipeline_rel and f not in main_funcs})
    entries = [{"file": f, "function": q, "line": t, "class": cls[(f, q, t)][0],
                "rule": cls[(f, q, t)], "source": "replay" if (f, q, t) in golden else "upstream"}
               for f, q, t in sorted(allnew)]
    earlier = [{"file": f, "function": q, "line": t, "class": r[0], "rule": r,
                "source": "earlier commits"} for f, q, t, r in EARLIER_FORMS if (f, q, t) not in allnew]
    pathcheck.ALLOWLIST.write_text(json.dumps(
        {"generated_against": f"origin/main {MAIN}", "rules": RULES, "entries": entries + earlier,
         "dropped_calls": dropped}, indent=1) + "\n")
    _write_doc(entries, dropped, len(files), earlier)
    counts = {c: sum(1 for e in entries if e["class"] == c) for c in "abc"}
    print(f"new lines executed: {len(entries)} (replay {len(golden)}, upstream-only "
          f"{len(upstream)}); a={counts['a']} b={counts['b']} c={counts['c']}")
    return 0


def _write_doc(entries: list[dict], dropped: list[str], n_files: int,
               earlier: list[dict]) -> None:
    by_rule: dict[str, int] = {}
    for e in entries:
        by_rule[e["rule"]] = by_rule.get(e["rule"], 0) + 1
    a = sum(1 for e in entries if e["class"] == "a")
    b = sum(1 for e in entries if e["class"] == "b")
    out = [
        "# Default-path equivalence",
        "",
        "Generated by `tests/golden/gen_default_path_allowlist.py`; do not edit by hand.",
        "",
        (f"Under default settings the only new lines executed are the {len(entries)} flag checks "
         "and hook defaults listed below, and the function-call sequence of every golden case "
         "and of `SelfEvolvePipeline.__init__` equals origin/main's."),
        "",
        "## Method",
        "",
        ("- **Runs traced:** the golden replay (58 cases), one path case "
         "(`SelfEvolvePipeline.__init__` on a minimal campaign naming an upstream benchmark, "
         "stub table `_STUBBED_INIT` = `tree.new_id`), and origin/main's "
         f"{n_files} unmodified test files, with every `DARWINX_*` and `META_AGENT` cleared, "
         "under `sys.settrace`. Only lines executed inside a function body count. Module and class "
         "bodies (imports, `def` lines, dataclass fields) run at import time and say nothing about "
         "a run's path; line coverage tools count them, which is why this check does not use one."),
        ("- **New line:** a traced line whose key (file, enclosing function, text with comments "
         f"stripped and whitespace collapsed) does not occur in that file at origin/main "
         f"`{MAIN}`. A main line that only moved or was re-indented inside its own function is "
         "not new. Also counted: an origin/main line the traced cases execute here but did not "
         "execute on origin/main (main code that only a new call reaches)."),
        ("- **Not detected:** a new line whose text equals an origin/main line in the same "
         "function has the same key, so it is not detected as new. The call-sequence replay "
         "covers reordered or repeated calls."),
        ("- **Classes:** (a) a flag or dispatch check, (b) an `EvolveHooks` default (no-op or "
         "identity), (c) anything else. A (c) line is a leak to gate or remove, never to "
         "allowlist; the generator refuses to write while one exists."),
        ("- **Frozen:** (a) and (b) are frozen in "
         "`tests/fixtures/golden_main/default_path_allowlist.json`. "
         "`tests/unit/test_default_path_allowlist.py` re-traces the golden replay and the path "
         "case and fails on "
         "any executed line that origin/main's replay did not execute "
         "(`default_path_main_executed.json`) and that is not in the allowlist."),
        ("- **Call sequence:** `tests/fixtures/golden_main/calls/<case>.json` holds the "
         "`vendor/evolve/pipeline.py` functions each golden case and the path case enter on "
         "origin/main, in order "
         "(generated on `73e112f` by `gen_main_paths.py`). "
         "`tests/unit/test_golden_call_sequence.py` replays every case on this tree, drops the "
         f"{len(dropped)} new dispatch functions below, and requires the rest to equal "
         "origin/main's sequence exactly."),
        "",
        "## Counts",
        "",
        "| Class | Lines |",
        "|---|---|",
        f"| (a) flag or dispatch check | {a} |",
        f"| (b) EvolveHooks default | {b} |",
        "| (c) anything else | 0 |",
        f"| **total** | **{len(entries)}** |",
        "",
        "| Rule | Meaning | Lines |",
        "|---|---|---|",
    ]
    out += [f"| `{r}` | {RULES[r]} | {by_rule.get(r, 0)} |" for r in RULES]
    if earlier:
        out += ["", (f"The allowlist file also keeps {len(earlier)} older form(s) of these checks that "
                     "earlier commits of this PR execute (not on this tree), so every commit passes "
                     "its own test: ") + "; ".join(f"`{e['function']}`: `{e['line']}`" for e in earlier)
                + "."]
    out += ["", "Dropped from the call-sequence replay (new dispatch functions; each body is in "
            "the list below): " + ", ".join(f"`{d}`" for d in dropped) + ".", "",
            "## Every new line executed under defaults", "",
            "| File | Function | Line | Class | Rule | Reached by |", "|---|---|---|---|---|---|"]
    for e in entries:
        text = e["line"].replace("|", "\\|")
        out.append(f"| `{e['file']}` | `{e['function']}` | `{text}` | {e['class']} | "
                   f"`{e['rule']}` | {e['source']} |")
    DOC.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
