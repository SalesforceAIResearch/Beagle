"""R49 addendum (ported, core part): the lineage history quotes the plan's ``## Hypothesis``
paragraph, capped. The analyze-template sentence asking for it lives in the benchmark's prompt set
(``prompt_dir``), not in core."""
from __future__ import annotations

from beagle.algorithms.darwinx.vendor.evolve import lineage_history as lh

PLAN = "## Plan\nEdit the calendar skill.\n\n## Hypothesis\nOne entry per date should help 043 and 069.\n"


def test_hypothesis_extraction_and_cap() -> None:
    assert lh.hypothesis_of(PLAN) == "One entry per date should help 043 and 069."
    assert lh.hypothesis_of("## Plan\nno hypothesis\n") == ""
    long = lh.hypothesis_of("## Hypothesis\n" + "word " * 400 + "\n## Next\nx")
    assert len(long) == lh.HYPOTHESIS_CAP and long.endswith("...")
