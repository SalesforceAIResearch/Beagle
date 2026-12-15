"""Shared drivers for the ``proposer_sandbox`` tests (ported from the osworld-v2 sandbox tests).

* :class:`SandboxHooks`: an EvolveHooks with ``claimed_instructions`` and ``lane_scope``, standing
  in for a benchmark plugin (the osworld-v2 tests used the plugin's task files and its
  ``harness/`` / ``env/`` layout).
* :data:`HOST`, :func:`policy`: a fake host layout (``/fx/host``) for the deny / strip rules.
* :func:`git`, :func:`evolvee`: an evolvee repo whose skills live under ``memory/``.
* :func:`stage_pipe`: a bare pipeline for ``_run_proposer`` / ``_stop_for_sandbox``.
* :func:`iteration_pipe`: the golden harness's pipeline (``_run_iteration``) with
  ``proposer_sandbox`` on, on a real evolvee repo.
"""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from beagle.algorithms.darwinx._launch import prepare_import_path
from beagle.benchmarks.base import EvolveHooks
from tests.unit import task_mean_support as tm

prepare_import_path()
from evolve import pipeline, sandbox

LOG = logging.getLogger("sandbox-test")
HOST = "/fx/host"
HIDE = [f"{HOST}/beagle", f"{HOST}/beagle-runs", f"{HOST}/teacher_index", f"{HOST}/evolvee",
        f"{HOST}/eval_campaigns"]
GLOBS = [f"{HOST}/Bench-V9*", f"{HOST}/bench-memory-*"]


def policy(**overrides) -> sandbox.Policy:
    values = {"hide_paths": HIDE, "strip_globs": GLOBS, "home": HOST, **overrides}
    return sandbox.Policy.from_config(values["hide_paths"], values["strip_globs"], values["home"])


class SandboxHooks(EvolveHooks):
    """``instructions`` per task (missing = blank); ``lanes`` = lane -> lane_scope dict."""

    def __init__(self, instructions: dict[str, str] | None = None,
                 lanes: dict[str, dict] | None = None) -> None:
        self.instructions = dict(instructions or {})
        self.lanes = dict(lanes or {})
        self.asked: list[list[str]] = []

    def claimed_instructions(self, task_ids):
        self.asked.append(list(task_ids))
        return {t: self.instructions[t] for t in task_ids if t in self.instructions}

    def lane_scope(self, lane):
        return self.lanes.get(lane)


LANES = {"code": {"allow": ["harness/"], "deny": ["harness/agentpkg/"]},
         "env": {"allow": ["env/"], "tree": "harness"}}


def git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


def evolvee(tmp_path: Path, *dirs: str) -> tuple[Path, str]:
    """``monet`` with ``memory/README.md`` (+ ``dirs``, each with a ``.keep``), one commit."""
    monet = Path(tmp_path) / "monet"
    (monet / "memory").mkdir(parents=True)
    (monet / "memory" / "README.md").write_text("seed\n")
    for name in dirs:
        (monet / name).mkdir(parents=True, exist_ok=True)
        (monet / name / ".keep").write_text("")
    git(monet, "init", "-q")
    git(monet, "add", "-A")
    git(monet, "commit", "-q", "-m", "seed")
    return monet, git(monet, "rev-parse", "HEAD")


def stage_pipe(tmp_path: Path, monet: Path, *, hooks=None, claimed=(), **cfg_overrides):
    """A bare pipeline for one sandboxed stage: logs under ``tmp_path``, decisions recorded."""
    p = pipeline.SelfEvolvePipeline.__new__(pipeline.SelfEvolvePipeline)
    p.log = LOG
    p.cfg = tm.cfg(**{"gate_basis": "legacy", "proposer_sandbox": True,
                      "sandbox_hide_paths": HIDE, "sandbox_strip_globs": GLOBS, **cfg_overrides})
    p._hooks = hooks if hooks is not None else SandboxHooks()
    p._skill_root = lambda: "memory"
    p.pipeline_id = "sb1"
    p.claimed_tasks = list(claimed)
    p.worktree = SimpleNamespace(monet_dir=str(monet), eval_dir=str(Path(tmp_path) / "eval"))
    p.child_node = SimpleNamespace(id="n1")
    p.campaign_dir = Path(tmp_path) / "campaign"
    p.cursor_log_dir = Path(tmp_path) / "cursor_logs"
    p.pipeline_log_dir = Path(tmp_path) / "stage"
    for d in (p.campaign_dir, p.cursor_log_dir, p.pipeline_log_dir):
        d.mkdir(parents=True, exist_ok=True)
    p._skill_teacher_files = []
    p.decisions = []
    p._write_decision = lambda i, line: p.decisions.append(line)
    p._persist_iteration_outcome = lambda *a, **k: None
    return p


class Stop(Exception):
    """Raised by the commits_since spy so a test stops before the guard layers."""


def iteration_pipe(tmp_path: Path, monet: Path, *, hooks=None, code_node: bool = False,
                   **cfg_overrides):
    """The golden harness's ``_run_iteration`` pipeline on ``monet``, ``proposer_sandbox`` on.
    Prompts, DB writes and archiving are stubbed; ``_run_proposer`` is the test's to set."""
    from tests.golden import harness
    inp = {"pipeline_kind": "evolve", "guard_enabled": True, "pipeline_id": "sb-pid",
           "claimed_tasks": [], "parent": {"id": "parentnode", "commit_sha": "p" * 40}}
    p = harness._pipeline(harness.modules(), inp, tmp_path)
    p.cfg = tm.cfg(**{**{k: getattr(p.cfg, k) for k in vars(p.cfg)}, "gate_basis": "legacy",
                      "proposer_sandbox": True,
                      **({"skill_rate": 0.0} if code_node else {}),    # a code node's own rate
                      **cfg_overrides})
    p._hooks = hooks if hooks is not None else SandboxHooks(lanes=LANES)
    p._skill_root = lambda: "memory"
    p.worktree = SimpleNamespace(monet_dir=str(monet), eval_dir=str(monet.parent),
                                 monet_branch="fx-branch")
    p.pipeline_log_dir = Path(tmp_path) / "stage"
    p.pipeline_log_dir.mkdir(parents=True, exist_ok=True)
    p._env_node = False
    p._code_node = code_node
    p._skill_implement_sent_back = False
    p.decisions = []
    def noop(*a, **k):
        return None
    for name in ("_persist_iteration_outcome", "_save_prompt", "_effort_append",
                 "_write_files_written"):
        setattr(p, name, noop)
    p._write_decision = lambda i, line: p.decisions.append(line)
    p._iteration_input_logs = lambda i: Path("/fx/job-missing")
    p._render_analyze_prompt = lambda i, logs: "analyze"
    p._render_implement_prompt = lambda i, path, text: "implement"
    p._render_review_prompt = lambda i, base: "review"
    p._skill_coverage_gap = list
    return p


def proposer(monet: Path, stages: list[str], *, breach_at: str | None = None,
             breach: str = "deny"):
    """A ``_run_proposer`` stand-in: implement writes ``memory/wps/SKILL.md``; the review
    returns normally without committing (the sandboxed stage has no .git)."""
    def run(i, stage, prompt, **kwargs):
        stages.append(stage)
        if stage == "implement":
            (monet / "memory" / "wps").mkdir(parents=True, exist_ok=True)
            (monet / "memory" / "wps" / "SKILL.md").write_text("# skill\n")
        text = "## Plan\n" + "x" * 300 if stage == "analyze" else "ok"
        return SimpleNamespace(error=None, text=text, usage={}), (breach if stage == breach_at else None)
    return run
