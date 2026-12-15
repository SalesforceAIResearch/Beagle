"""Lanes (skill_rate / env_rate): skill, code and env nodes.

Ported from osworld-v2 (the lane parts of pipeline.py, and the core part of test_skill_gate_1120),
against fake EvolveHooks. The rates come from cfg, never from
DARWINX_GATE_* variables. Unset rates (the default) = one lane, exactly MAIN.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from beagle.benchmarks.base import EvolveHooks
from tests.golden import harness
from tests.unit import task_mean_support as tm

pipeline = tm.pipeline


def _pipe(**cfg):
    p = tm.pipe(["018", "029"], **cfg)
    p.campaign_dir = Path("/nonexistent-campaign")
    return p


# ── lane draws ─────────────────────────────────────────────────────────────────

def test_unset_rates_are_one_lane(monkeypatch) -> None:
    for name in ("DARWINX_GATE_ENV_RATE", "DARWINX_GATE_SKILL_RATE"):
        monkeypatch.setenv(name, "1" if "ENV" in name else "0")   # never read
    p = _pipe()
    recorded = []
    p._record_variant_kind = recorded.append
    assert (p._is_env_node(), p._is_code_node(), p._is_lane_node()) == (False, False, False)
    assert recorded == []
    for name in ("skill_rate", "env_rate", "env_target", "env_target_doc", "code_theme", "code_trace"):
        assert pipeline.PipelineConfig.__dataclass_fields__[name].default is None


@pytest.mark.parametrize("skill, env, want", [
    (0.0, None, "code"), (0.0, 0.0, "code"), (0.5, None, "skill"), (1.0, 0.0, "skill"),
    (None, 1.0, "env"), (0.0, 1.0, "env"), (None, 0.0, "skill"),
])
def test_rates_pick_the_lane(skill, env, want) -> None:
    p = _pipe(skill_rate=skill, env_rate=env)
    recorded = []
    p._record_variant_kind = recorded.append
    got = "env" if p._is_env_node() else "code" if p._is_code_node() else "skill"
    assert got == want
    assert recorded == ([] if want == "skill" else [want])
    p._is_env_node(), p._is_code_node()                          # decided once
    assert len(recorded) == (0 if want == "skill" else 1)


def test_env_draw_is_a_stable_hash_of_the_pipeline_id() -> None:
    drawn = []
    for n in range(200):
        p = _pipe(env_rate=0.3)
        p.pipeline_id = f"p{n}"
        p._record_variant_kind = lambda kind: None
        drawn.append(p._is_env_node())
        p2 = _pipe(env_rate=0.3)
        p2.pipeline_id = f"p{n}"
        p2._record_variant_kind = lambda kind: None
        assert p2._is_env_node() == drawn[-1]
    assert 30 < sum(drawn) < 90


def test_lane_nodes_are_never_prune_or_consolidate(monkeypatch) -> None:
    monkeypatch.setenv("DARWINX_GATE_PRUNE_ENABLED", "1")
    monkeypatch.setenv("DARWINX_GATE_PRUNE_RATE", "1.0")
    monkeypatch.setenv("DARWINX_GATE_CONSOLIDATE_ENABLED", "1")
    p = _pipe(skill_rate=0.0)
    p._record_variant_kind = lambda kind: None
    p._prune_node = None
    p._consolidate_node = None
    p._must_consolidate = lambda: True
    assert p._is_consolidate_node() is False and p._is_prune_node() is False


# ── gates ──────────────────────────────────────────────────────────────────────

def _gate_pipe(parents: dict[str, float], **cfg):
    p = _pipe(**cfg)
    p.claimed_tasks = list(parents)
    p._record_variant_kind = lambda kind: None
    p._parent_ksample_pass_rate = lambda task: (parents[task], None, "test")
    p._parent_ksample_scores = lambda task: ([], "")
    return p


def _outcome(rates: dict[str, float], *, canary: bool = True):
    return SimpleNamespace(canary_passed=canary, failed_canary_tasks=[] if canary else ["073"],
                           pass_rates_per_task=dict(rates), partial_means_per_task={},
                           scores_per_task={}, mini_eval_job_dir=None)


@pytest.mark.parametrize("lane", [{}, {"skill_rate": 0.5}])
def test_skill_gate_flat_up_down(lane) -> None:
    """test_skill_gate_1120: a skill node keeps a child only when a claimed task rises."""
    p = _gate_pipe({"018": 0.5, "029": 1.0}, **lane)
    assert p._mini_eval_accepts(_outcome({"018": 0.5, "029": 1.0})) is False
    assert p._skill_gate_detail == "no_change"
    p = _gate_pipe({"018": 0.0, "029": 0.5}, **lane)
    assert p._mini_eval_accepts(_outcome({"018": 1.0, "029": 0.5})) is True
    assert p._skill_gate_detail == "keep"
    p = _gate_pipe({"018": 1.0, "029": 0.5}, **lane)
    assert p._mini_eval_accepts(_outcome({"018": 0.0, "029": 1.0})) is False
    assert p._skill_gate_detail == "down"


def test_code_node_takes_the_code_gate() -> None:
    p = _gate_pipe({"018": 0.0}, skill_rate=0.0)
    p._skill_gate_accepts = lambda o: pytest.fail("a code node must not take the skill gate")
    p._reasoned_verdict_decision = lambda o: pytest.fail("nor the reasoned verdict")
    assert p._mini_eval_accepts(_outcome({"018": 1.0})) is True
    assert p._mini_eval_accepts(_outcome({"018": 1.0}, canary=False)) is False


def test_env_node_takes_the_env_gate() -> None:
    p = _gate_pipe({"018": 0.0}, env_rate=1.0)
    p._code_gate_accepts = lambda o: pytest.fail("an env node must not take the code gate")
    p._env_repro_holds = lambda: True
    assert p._mini_eval_accepts(_outcome({"018": 0.0})) is True
    assert p._mini_eval_accepts(_outcome({"018": 1.0}, canary=False)) is False


def test_env_gate_without_a_benchmark_scope_is_a_gate_error(tmp_path) -> None:
    p = _gate_pipe({"018": 0.0}, env_rate=1.0)
    p.worktree = SimpleNamespace(monet_dir=str(tmp_path))
    assert p._mini_eval_accepts(_outcome({"018": 0.0})) is False
    assert p._env_gate_error == "env gate error: the benchmark gives no env lane scope"


def test_claimed_escalation_skips_env_nodes() -> None:
    p = _gate_pipe({"018": 0.0}, env_rate=1.0, canary_escalate_k=3)
    assert p._claimed_escalation(_outcome({"018": 1.0}), set()) == {}


def test_fault_count_is_void_samples_plus_varying_tasks(tmp_path) -> None:
    job = tm.job(tmp_path / "job", {"a": [1.0, 0.0, 1.0], "b": [1.0, 1.0], "c": [0.5, 0.5]})
    (job / "tasks" / "c__s1" / "infra.json").write_text("{}")
    p = _pipe(env_rate=1.0, subset_tasks=["a", "b", "c"])
    assert p._fault_count(job, ["a", "b", "c"]) == 2               # a varies; c has one void
    assert p._fault_count(job, ["b"]) == 0
    assert p._fault_count(tmp_path / "missing", ["a"]) is None
    single = tm.job(tmp_path / "one", {"a": [1.0]})
    assert p._fault_count(single, ["a"]) is None


# ── the env repro, through hooks.lane_scope and hooks.env_gate ─────────────────

class EnvHooks(tm.FakeHooks):
    """env/ holds ``fix.patch`` files; applying one writes its text to ``<tree>/harness/FIXED``."""

    def __init__(self, refuse: str | None = None) -> None:
        super().__init__()
        self.refuse = refuse
        self.applied: list[tuple[str, str]] = []

    def lane_scope(self, lane):
        if lane == "env":
            return {"allow": ["env/"], "tree": "harness"}
        return {"allow": ["harness/"], "deny": ["harness/vendored/"]}

    def env_gate(self, repo_root, patch_dir):
        self.applied.append((Path(repo_root).name, Path(patch_dir).as_posix()))
        if self.refuse:
            return self.refuse
        patch = Path(patch_dir) / "fix.patch"
        if patch.is_file():
            (Path(repo_root) / "harness" / "FIXED").write_text(patch.read_text())
        return None


REPRO = """import sys, pathlib
tree = pathlib.Path(sys.argv[1])
sys.exit(0 if (tree / "FIXED").is_file() else {parent_exit})
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _env_repo(tmp_path: Path, *, fix: bool, parent_exit: int = 1) -> tuple[Path, str]:
    repo = tmp_path / "monet"
    (repo / "harness").mkdir(parents=True)
    (repo / "harness" / "agent.py").write_text("x = 1\n")
    (repo / "env").mkdir()
    (repo / "env" / "test_fix.py").write_text(REPRO.format(parent_exit=parent_exit))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "parent")
    parent = _git(repo, "rev-parse", "HEAD")
    if fix:
        (repo / "env" / "fix.patch").write_text("fixed\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "node")
    return repo, parent


def _env_pipe(repo: Path, parent: str, hooks: EnvHooks):
    p = _pipe(env_rate=1.0)
    p._record_variant_kind = lambda kind: None
    p._hooks = hooks
    p.worktree = SimpleNamespace(monet_dir=str(repo))
    p.parent_node = SimpleNamespace(id="parent", commit_sha=parent, parent_id=None, job_log_path=None)
    return p


def test_env_repro_holds_when_the_node_fixes_what_the_parent_fails(tmp_path) -> None:
    repo, parent = _env_repo(tmp_path, fix=True)
    hooks = EnvHooks()
    p = _env_pipe(repo, parent, hooks)
    assert p._env_repro_holds() is True
    assert len(hooks.applied) == 2 and hooks.applied[1][1] == (repo / "env").as_posix()
    assert "env-parent" not in _git(repo, "worktree", "list")    # the scratch worktree is gone


def test_env_repro_fails_when_the_node_does_not_fix_it(tmp_path) -> None:
    repo, parent = _env_repo(tmp_path, fix=False)
    p = _env_pipe(repo, parent, EnvHooks())
    assert p._env_repro_holds() is False
    assert p.__dict__.get("_env_gate_error") is None


def test_a_parent_that_passes_is_not_a_reproduction(tmp_path) -> None:
    repo, parent = _env_repo(tmp_path, fix=True, parent_exit=0)
    p = _env_pipe(repo, parent, EnvHooks())
    assert p._env_repro_holds() is False
    assert p._env_gate_error == "env gate error: parent exit 0 is not a reproduction"


def test_a_refused_patch_is_a_gate_error(tmp_path) -> None:
    repo, parent = _env_repo(tmp_path, fix=True)
    p = _env_pipe(repo, parent, EnvHooks(refuse="hunk 1 failed"))
    assert p._env_repro_holds() is False
    assert p._env_gate_error == "env gate error: hunk 1 failed"


def test_the_repro_runs_with_this_interpreter(tmp_path) -> None:
    repo, parent = _env_repo(tmp_path, fix=True)
    p = _env_pipe(repo, parent, EnvHooks())
    pythons = []
    p._run_repro = lambda python, test, tree_dir, timeout_s: pythons.append(python) or (
        1 if "parent" in tree_dir.parent.name else 0)
    assert p._env_repro_holds() is True and set(pythons) == {sys.executable}


class PythonHooks(EnvHooks):
    def __init__(self, python: str) -> None:
        super().__init__()
        self.python = python

    def lane_scope(self, lane):
        scope = super().lane_scope(lane)
        return {**scope, "python": self.python} if lane == "env" else scope


def test_the_repro_runs_with_the_scopes_python(tmp_path) -> None:
    """lane_scope("env")["python"] is the interpreter the repro tests run under."""
    repo, parent = _env_repo(tmp_path, fix=True)
    marker = tmp_path / "ran.txt"
    fake = tmp_path / "bin" / "fake-python"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/sh\necho "$1" >> "{marker}"\nexec "{sys.executable}" "$@"\n')
    fake.chmod(0o755)
    p = _env_pipe(repo, parent, PythonHooks(str(fake)))
    assert p._env_repro_holds() is True
    assert [Path(line).name for line in marker.read_text().splitlines()] == ["test_fix.py"] * 2


# ── iteration: Layer 2 scope, the gate error, finalize ─────────────────────────

SCOPE_DIFF = ("diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1,2 @@\n x\n+y = 2\n")


@pytest.mark.parametrize("path, lane, bad", [
    ("harness/agent.py", {"skill_rate": 0.0}, False),
    ("harness/vendored/core.py", {"skill_rate": 0.0}, True),
    ("src/agent.py", {"skill_rate": 0.0}, True),
    ("env/fix.patch", {"env_rate": 1.0}, False),
    ("harness/agent.py", {"env_rate": 1.0}, True),
    ("SEEN.json", {"skill_rate": 0.0}, False),                     # R37(5) bookkeeping
    ("src/agent.py", {}, False),                                  # skill node: no lane scope
])
def test_layer2_lane_scope(tmp_path, monkeypatch, path, lane, bad) -> None:
    out, _p, _rec = tm.run_iteration(
        tmp_path, monkeypatch, claimed={"018": [1.0] * 3}, canaries={}, parent={"018": [0.0] * 3},
        hooks=EnvHooks(), diff=SCOPE_DIFF.format(p=path), **lane)
    scope = [v for v in out.guard_violations if isinstance(v, str) and "-scope:" in v]
    assert bool(scope) is bad, out.guard_violations


def test_default_hooks_check_no_lane_scope(tmp_path, monkeypatch) -> None:
    out, _p, _rec = tm.run_iteration(
        tmp_path, monkeypatch, claimed={"018": [1.0] * 3}, canaries={}, parent={"018": [0.0] * 3},
        diff=SCOPE_DIFF.format(p="src/agent.py"), skill_rate=0.0)
    assert not [v for v in out.guard_violations if isinstance(v, str) and "-scope:" in v]


def test_env_gate_error_keeps_the_commit(tmp_path, monkeypatch) -> None:
    out, p, _rec = tm.run_iteration(
        tmp_path, monkeypatch, claimed={"018": [1.0] * 3}, canaries={}, parent={"018": [0.0] * 3},
        diff=SCOPE_DIFF.format(p="env/fix.patch"), env_rate=1.0)
    assert out.reverted is False
    assert out.reason == "env gate error: the benchmark gives no env lane scope"
    assert p._gate_error == out.reason and p._gate_error_shas == ["c1"]


def test_finalize_after_a_gate_error_leaves_the_node_unevaluated(monkeypatch) -> None:
    p = _pipe(env_rate=1.0)
    p.child_node = SimpleNamespace(id="child", commit_sha="c" * 40, commits=[])
    p._gate_error, p._gate_error_shas = "env gate error: x", ["c2", "c1"]
    updates, done = [], []
    monkeypatch.setattr(pipeline.tree, "update_node", lambda conn, nid, **kw: updates.append(kw))
    monkeypatch.setattr(pipeline.tree, "get_node", lambda conn, nid: p.child_node)
    p._push_child_branch = lambda: True
    p._mark_done = done.append
    assert p._finalize() == 0
    assert updates == [{"status": "unevaluated", "commit_sha": "c2", "commits_json": ["c1", "c2"]}]
    assert done == ["unevaluated"]


# ── prompts ────────────────────────────────────────────────────────────────────

LANE_TEMPLATE = ("{kind} {{{{ env_target }}}}|{{{{ env_target_doc }}}}|{{{{ env_dossier }}}}|"
                 "{{{{ code_theme }}}}|{{{{ code_trace }}}}|{{{{ prior_attempts }}}}|{{{{ plan_text }}}}\n")


def _prompt(tmp_path, builder: str, **cfg) -> str:
    inp = {"builder": builder, "claimed_tasks": ["018"], "gate_basis": "task_mean", **cfg}
    with harness.case_env():
        p = harness._pipeline(harness.modules(), inp, tmp_path)
        try:
            if builder == "analyze":
                return p._render_analyze_prompt(1, Path("/fx/job-missing"))
            return p._render_implement_prompt(1, Path("/fx/plan.md"), "the plan")
        finally:
            p.conn.close()


@pytest.fixture
def prompt_dir(tmp_path) -> Path:
    d = tmp_path / "overlay"
    d.mkdir()
    (d / "env_implement.md").write_text(LANE_TEMPLATE.format(kind="ENV"))
    (d / "code_implement.md").write_text(LANE_TEMPLATE.format(kind="CODE"))
    return d


@pytest.mark.parametrize("builder", ["analyze", "implement"])
def test_lane_nodes_read_their_template_with_the_cfg_slots(tmp_path, prompt_dir, builder) -> None:
    code = _prompt(tmp_path, builder, skill_rate=0.0, prompt_dir=str(prompt_dir),
                   code_theme="retries", code_trace="/fx/trace.json")
    plan = "the plan" if builder == "implement" else ""
    assert code == f"CODE |||retries|/fx/trace.json|(none)|{plan}\n"
    env = _prompt(tmp_path, builder, env_rate=1.0, prompt_dir=str(prompt_dir),
                  env_target="guest setup", env_target_doc="see the doc")
    assert env == f"ENV guest setup|see the doc||||(none)|{plan}\n"


def test_a_lane_without_its_template_fails_loudly(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="code_implement.md"):
        _prompt(tmp_path, "implement", skill_rate=0.0)


def test_skill_nodes_keep_the_default_templates(tmp_path, prompt_dir) -> None:
    default = _prompt(tmp_path, "implement")
    assert _prompt(tmp_path, "implement", skill_rate=0.5, prompt_dir=str(prompt_dir)) == default


def test_lane_nodes_get_no_skill_evidence() -> None:
    p = _pipe(skill_rate=0.0, self_contrast_traces=True, failing_claimed_traces=True)
    p._record_variant_kind = lambda kind: None
    p._skill_teacher_block = lambda: pytest.fail("no skill evidence on a lane node")
    assert p._evidence_blocks() == ""
    p.worktree = SimpleNamespace(monet_dir="/fx")
    assert p._repair_plan() is None


def test_prior_lane_attempts_read_this_lanes_verdicts(tmp_path) -> None:
    p = _pipe(skill_rate=0.0, campaign="camp")
    p._record_variant_kind = lambda kind: None
    p.campaign_dir = tmp_path
    (tmp_path / "variant_kinds.jsonl").write_text("".join(
        json.dumps({"node_id": n, "kind": k}) + "\n" for n, k in
        (("n1", "code"), ("n2", "env"), ("n3", "code"))))
    p.conn.execute("CREATE TABLE iteration_outcomes (campaign TEXT, node_id TEXT, iteration INT, reason TEXT)")
    p.conn.execute("INSERT INTO iteration_outcomes VALUES ('camp', 'n1', 1, 'NO-GO: flaky retry')")
    p.conn.execute("INSERT INTO iteration_outcomes VALUES ('camp', 'n2', 1, 'NO-GO: env')")
    assert p._prior_lane_attempts() == "- n1\nNO-GO: flaky retry"
    assert _pipe()._prior_lane_attempts() == ""


# ── config ─────────────────────────────────────────────────────────────────────

def test_rates_need_task_mean_and_a_fraction() -> None:
    from beagle.algorithms.darwinx.config import DarwinXConfig
    for name in ("skill_rate", "env_rate"):
        with pytest.raises(ValueError, match="requires gate_basis='task_mean'"):
            DarwinXConfig(**{name: 0.5})
        with pytest.raises(ValueError, match=r"within \[0, 1\]"):
            DarwinXConfig(**{name: 1.5, "gate_basis": "task_mean"})
        assert getattr(DarwinXConfig(**{name: 0.0, "gate_basis": "task_mean",
                                        "prompt_dir": "/fx/prompts"}), name) == 0.0
    assert DarwinXConfig().to_driver_env() == {}


def test_config_refuses_proposer_sandbox_with_a_code_or_env_lane() -> None:
    from beagle.algorithms.darwinx.config import DarwinXConfig
    base = {"gate_basis": "task_mean", "prompt_dir": "/fx/prompts", "proposer_sandbox": True}
    for fields in ({"env_rate": 0.2}, {"skill_rate": 0.0}, {"skill_rate": 0.5}):
        with pytest.raises(ValueError, match="proposer_sandbox supports skill nodes only"):
            DarwinXConfig(**base, **fields)
    for fields in ({}, {"skill_rate": 1.0}, {"env_rate": 0.0}):
        assert DarwinXConfig(**base, **fields).proposer_sandbox is True
    assert DarwinXConfig(gate_basis="task_mean", prompt_dir="/fx/prompts", env_rate=0.2).env_rate == 0.2


def test_rates_need_prompt_dir() -> None:
    from beagle.algorithms.darwinx.config import DarwinXConfig
    for name in ("skill_rate", "env_rate"):
        with pytest.raises(ValueError, match=f"{name} requires prompt_dir"):
            DarwinXConfig(**{name: 0.0, "gate_basis": "task_mean"})


# ── launch preflight: the lane templates exist in prompt_dir ───────────────────

@pytest.mark.parametrize("rates,files,missing", [
    ({"env_rate": 0.2}, [], ["env_implement.md for the env lane"]),
    ({"env_rate": 0.2, "skill_rate": 0.0}, ["code_implement.md"], ["env_implement.md for the env lane"]),
    ({"skill_rate": 0.0}, ["env_implement.md"], ["code_implement.md for the code lane"]),
    ({"skill_rate": 0.0, "env_rate": 0.0}, [], ["code_implement.md for the code lane"]),
])
def test_launch_refuses_a_lane_without_its_template(tmp_path, rates, files, missing) -> None:
    from beagle.algorithms.darwinx import _launch
    for name in files:
        (tmp_path / name).write_text("x")
    cfg = SimpleNamespace(**{"skill_rate": None, "env_rate": None, **rates}, prompt_dir=str(tmp_path))
    with pytest.raises(ValueError, match="lane template missing from prompt_dir") as err:
        _launch.check_lane_templates(cfg)
    assert all(m in str(err.value) for m in missing)
    assert not any(name in str(err.value) for name in files)     # present files are not named


@pytest.mark.parametrize("rates,files", [
    ({}, []),                                                  # both unset: no lane
    ({"skill_rate": 0.6}, []),                                 # no lane can be drawn
    ({"env_rate": 0.0, "skill_rate": 0.5}, []),
    ({"env_rate": 0.2, "skill_rate": 0.0}, ["env_implement.md"]),   # env lane: no code nodes
    ({"skill_rate": 0.0}, ["code_implement.md"]),
])
def test_launch_accepts_the_templates_a_drawable_lane_needs(tmp_path, rates, files) -> None:
    from beagle.algorithms.darwinx import _launch
    for name in files:
        (tmp_path / name).write_text("x")
    cfg = SimpleNamespace(**{"skill_rate": None, "env_rate": None, **rates}, prompt_dir=str(tmp_path))
    _launch.check_lane_templates(cfg)


def test_launch_checks_lane_templates_before_the_campaign_starts() -> None:
    import inspect

    from beagle.algorithms.darwinx import algorithm
    src = inspect.getsource(algorithm)
    assert src.index("_launch.check_lane_templates(cfg)") < src.index("_launch.run_campaign(")


# ── pipeline start: env_rate needs the benchmark's env lane scope ──────────────

def _build(tmp_path, monkeypatch, hooks, **fields):
    monkeypatch.setattr(pipeline.run_config, "apply_driver_knobs", lambda path: None)
    monkeypatch.setattr(pipeline.run_config, "activate_evolver_from_config", lambda path: None)
    monkeypatch.setattr(pipeline, "_resolve_evolve_hooks", lambda path: (hooks, None))
    cfg = tm.cfg(**{"campaign": "lanes-test", "reports_root": tmp_path / "reports",
                    "repo_root": tmp_path, "config_path": tmp_path / "c.yaml",
                    "pipeline_id_override": None, **fields})
    return pipeline.SelfEvolvePipeline(cfg)


def test_env_rate_without_an_env_scope_refuses_at_start(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match=r"env_rate > 0 needs .*lane_scope\('env'\)"):
        _build(tmp_path, monkeypatch, tm.FakeHooks(), env_rate=0.2)


@pytest.mark.parametrize("hooks,fields", [
    (EnvHooks(), {"env_rate": 0.2}),            # the benchmark gives an env scope
    (tm.FakeHooks(), {"env_rate": 0.0}),        # no env lane
    (tm.FakeHooks(), {"skill_rate": 0.0}),      # code lane only
    (tm.FakeHooks(), {}),                       # rates unset
])
def test_pipeline_starts_when_the_env_lane_has_a_scope_or_is_off(tmp_path, monkeypatch, hooks, fields) -> None:
    p = _build(tmp_path, monkeypatch, hooks, **fields)
    p.conn.close()


@pytest.mark.parametrize("fields", [
    {"env_rate": 0.2},
    {"skill_rate": 0.0},
    {"skill_rate": 0.5},
    {"skill_rate": 1.0, "env_rate": 1.0},
])
def test_proposer_sandbox_with_a_code_or_env_lane_refuses_at_start(tmp_path, monkeypatch, fields) -> None:
    # The sandbox copies the lane trees in and never copies them back: refuse, never drop edits.
    with pytest.raises(ValueError, match=r"proposer_sandbox supports skill nodes only"):
        _build(tmp_path, monkeypatch, EnvHooks(), proposer_sandbox=True, **fields)


@pytest.mark.parametrize("fields", [{}, {"skill_rate": 1.0}, {"env_rate": 0.0}, {"skill_rate": 1.0, "env_rate": 0.0}])
def test_proposer_sandbox_with_skill_nodes_only_starts(tmp_path, monkeypatch, fields) -> None:
    p = _build(tmp_path, monkeypatch, EnvHooks(), proposer_sandbox=True, **fields)
    p.conn.close()


def test_default_hooks_have_no_lane_scope() -> None:
    assert EvolveHooks().lane_scope("env") is None and EvolveHooks().lane_scope("code") is None
    assert EvolveHooks().env_gate("/fx", "/fx/env") is None
