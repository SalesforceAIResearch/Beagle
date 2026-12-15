"""Default path, call by call: every golden case enters the same ``vendor/evolve/pipeline.py``
functions, in the same order, as on origin/main 73e112f.

``tests/fixtures/golden_main/calls/<case>.json`` was recorded on 73e112f by
``tests/golden/gen_main_paths.py``. The new dispatch functions a default run enters (the
allowlist's ``dropped_calls``: flag predicates such as ``_hook_on``) are dropped before the
comparison; nothing else is. There is no xfail list.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.golden import harness, pathcheck
from tests.golden.gen_main_paths import case_paths

DROPPED = set(json.loads(pathcheck.ALLOWLIST.read_text())["dropped_calls"])


def test_every_case_has_a_call_record() -> None:
    assert {p.stem for p in case_paths()} <= {p.stem for p in pathcheck.CALLS_DIR.glob("*.json")}


@pytest.mark.parametrize("path", case_paths(), ids=lambda p: p.stem)
def test_call_sequence_equals_main(path: Path) -> None:
    case = json.loads(path.read_text())
    harness.modules()
    _, t = pathcheck.trace(lambda: harness.run_case(case))
    got = [c for c in t.calls if c not in DROPPED]
    want = json.loads((pathcheck.CALLS_DIR / f"{case['id']}.json").read_text())
    assert got == want, f"{case['id']}: pipeline.py call sequence differs from origin/main"


@pytest.mark.parametrize("case", pathcheck.PATH_CASES, ids=lambda c: c["id"])
def test_path_case_equals_main(case: dict) -> None:
    """``SelfEvolvePipeline.__init__`` under defaults: same calls and same outputs (pipeline id,
    run.log lines, created directories) as on origin/main."""
    harness.modules()
    out, t = pathcheck.trace(lambda: pathcheck.run_path_case(case))
    want = json.loads((pathcheck.CALLS_DIR / f"{case['id']}.json").read_text())
    assert [c for c in t.calls if c not in DROPPED] == want
    assert out == json.loads(pathcheck.PATH_EXPECTED.read_text())[case["id"]]


def test_init_stub_table_is_spelled_out() -> None:
    assert pathcheck._STUBBED_INIT == ("tree.new_id",)


def test_dropped_calls_are_dispatch_functions_only() -> None:
    allow = json.loads(pathcheck.ALLOWLIST.read_text())
    funcs = {e["function"] for e in allow["entries"]
             if e["file"] == pathcheck.rel(pathcheck.PIPELINE)}
    assert DROPPED <= funcs


def test_a_changed_call_sequence_is_reported(monkeypatch) -> None:
    """One extra pipeline.py call in a prompt builder changes the recorded sequence."""
    m = harness.modules()
    orig = m.pl.SelfEvolvePipeline._dual_supervision_block
    monkeypatch.setattr(m.pl.SelfEvolvePipeline, "_dual_supervision_block",
                        lambda self: orig(self) + orig(self))
    path = next(p for p in case_paths() if p.stem == "prompt_analyze_evolve")
    case = json.loads(path.read_text())
    _, t = pathcheck.trace(lambda: harness.run_case(case))
    want = json.loads((pathcheck.CALLS_DIR / f"{case['id']}.json").read_text())
    assert [c for c in t.calls if c not in DROPPED] != want
