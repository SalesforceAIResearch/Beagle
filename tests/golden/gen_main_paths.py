"""Record origin/main's default path for every golden case. Run on origin/main 73e112f ONLY,
after ``gen_main_golden.py`` has written the case files:

    .venv/bin/python -B tests/golden/gen_main_paths.py

Writes, under ``tests/fixtures/golden_main/``:

* ``calls/<case>.json``: the qualified names of the ``vendor/evolve/pipeline.py`` functions the
  case enters, in order (``tests/unit/test_golden_call_sequence.py`` replays them), for every
  golden case and every path case (``pathcheck.PATH_CASES``: ``SelfEvolvePipeline.__init__``);
* ``path_cases.json``: each path case's outputs;
* ``default_path_main_executed.json``: every beagle/ line key the golden replay executes inside
  a function body (``tests/unit/test_default_path_allowlist.py`` subtracts it).

Both come from the same harness and stub tables as the case files, so a regeneration on 73e112f
is byte-identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.golden import harness, pathcheck


def case_paths() -> list[Path]:
    g = pathcheck.GOLDEN_DIR
    return sorted((g / "gate").glob("*.json")) + sorted((g / "prompts").glob("*.json"))


def main() -> int:
    harness.modules()
    pathcheck.CALLS_DIR.mkdir(parents=True, exist_ok=True)
    lines: set[tuple[str, int]] = set()
    for path in case_paths():
        case = json.loads(path.read_text())
        _, t = pathcheck.trace(lambda case=case: harness.run_case(case))
        (pathcheck.CALLS_DIR / f"{case['id']}.json").write_text(json.dumps(t.calls, indent=1) + "\n")
        lines |= t.lines
    expected = {}
    for case in pathcheck.PATH_CASES:
        out, t = pathcheck.trace(lambda case=case: pathcheck.run_path_case(case))
        (pathcheck.CALLS_DIR / f"{case['id']}.json").write_text(json.dumps(t.calls, indent=1) + "\n")
        expected[case["id"]] = out
        lines |= t.lines
    pathcheck.PATH_EXPECTED.write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")
    rows = pathcheck.as_json(pathcheck.keys(lines))
    pathcheck.MAIN_EXECUTED.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(case_paths())} golden and {len(pathcheck.PATH_CASES)} path call sequences, "
          f"{len(rows)} executed line keys")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
