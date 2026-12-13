"""R50-3: TASKS.json from a config uses lineage_root_commit (as the pipeline does) when set."""
from __future__ import annotations

import yaml

from beagle.benchmarks.osworld_v2 import tasks_report as tr
from tests.unit.osworld_v2 import osw_fixture as osw


def test_from_config_uses_the_lineage_root(tmp_path) -> None:
    cfg = osw.load(osw.EVOLVE, tmp_path)
    cfg["algorithm"]["hparams"]["lineage_root_commit"] = "1" * 40
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    _body, _run_dir, _results, root = tr.from_config(path)
    assert root == "1" * 40
    cfg["algorithm"]["hparams"].pop("lineage_root_commit")
    path.write_text(yaml.safe_dump(cfg))
    assert tr.from_config(path)[3] == cfg["evolvee"]["harness"]["source"]["ref"] == osw.REF
