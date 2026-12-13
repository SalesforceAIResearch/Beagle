"""OSWorld-V2 run configs for tests, filled in from the public templates.

The templates in ``examples/osworld_v2/`` carry ``<...>`` placeholders and ``/path/to/...``
paths. ``config_text`` replaces them with test values so a test can run the launcher's
checks (or the config seams) against the same file a user starts from. Nothing here reads
a host path: every path is under the test's ``tmp_path`` unless the caller passes one.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "examples" / "osworld_v2"
EVOLVE = TEMPLATES / "evolve_skill_lane.yaml"
ENV_LANE = TEMPLATES / "evolve_env_lane.yaml"
EVALUATE = TEMPLATES / "evaluate.yaml"

REF = "0123456789abcdef0123456789abcdef01234567"
EVOLVEE_MODEL = "claude-opus-4-8"
PROPOSER_MODEL = "claude-opus-5-5"
CLAIMED = ("072", "043")
CANARIES = ("073", "028")
HELDOUT = ("024", "056")


def _list(ids) -> str:
    return "[" + ", ".join(f'"{i}"' for i in ids) + "]"


def config_text(template: Path = EVOLVE, tmp: Path | None = None, *, ref: str = REF,
                claimed=CLAIMED, canaries=CANARIES, heldout=HELDOUT,
                evolvee_model: str = EVOLVEE_MODEL, proposer_model: str = PROPOSER_MODEL,
                tree: str | Path | None = None, repo: str | Path | None = None,
                checkout: str | Path | None = None, run_dir: str | Path | None = None) -> str:
    """The template's text with every placeholder filled."""
    base = Path(tmp) if tmp is not None else Path("/nonexistent")
    tree = str(tree or base / "osworld-v2-tree")
    repo = str(repo or base / "evolvee" / "opengcua.git")
    checkout = str(checkout or base / "evolvee" / "opengcua-checkout")
    text = Path(template).read_text(encoding="utf-8")
    pairs = [
        ('["<claimed task id>", "<claimed task id>", "<canary task id>", "<canary task id>"]',
         _list([*claimed, *canaries])),
        ('["<canary task id>", "<canary task id>"]', _list(canaries)),
        ('["<claimed task id>", "<claimed task id>"]', _list(claimed)),
        ('["<held-out task id>", "<held-out task id>"]', _list(heldout)),
        ('["<one task id>"]', _list(claimed[:1])),
        ("guard_canary_count: 2", f"guard_canary_count: {len(canaries)}"),
        ("<40-char commit of the root node>", ref),
        ("<40-char commit to evaluate>", ref),
        ("<evolvee model id>", evolvee_model),
        ("<proposer model id>", proposer_model),
        ("<aws region>", "us-east-1"),
        ("<your own OSWorld-V2 guest image id>", "image-example"),
        ("<the env failure this run fixes>", "a guest setup failure"),
        ("/path/to/osworld-v2-tree", tree),
        ("https://github.com/<your-org>/opengcua-evolvee.git", repo),
        ("/path/to/evolvee/opengcua-checkout", checkout),
    ]
    for old, new in pairs:
        text = text.replace(old, new)
    if run_dir is not None:
        text = text.replace("  dir: results\n", f"  dir: {run_dir}\n", 1)
    assert "<" not in "".join(l.split("#", 1)[0] for l in text.splitlines() if "doc:" not in l), \
        "unfilled placeholder in " + str(template)
    return text


def write_config(tmp: Path, template: Path = EVOLVE, name: str = "cfg.yaml", **kwargs) -> Path:
    """``config_text`` written to ``tmp / name``."""
    path = Path(tmp) / name
    path.write_text(config_text(template, tmp, **kwargs), encoding="utf-8")
    return path


def load(template: Path = EVOLVE, tmp: Path | None = None, **kwargs) -> dict:
    return yaml.safe_load(config_text(template, tmp, **kwargs))
