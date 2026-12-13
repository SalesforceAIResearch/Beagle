"""OSWorldEvolveHooks: each EvolveHooks method answered from the OSWorld-V2 episode layout."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from beagle.benchmarks import get
from beagle.benchmarks.base import EvolveHooks
from beagle.benchmarks.osworld_v2 import hooks as hooks_mod
from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks


def _episode(root: Path, name: str, *, score=None, void=None, crash=False, pngs=0) -> Path:
    d = root / "tasks" / name
    d.mkdir(parents=True, exist_ok=True)
    if score is not None:
        (d / "result.txt").write_text(f"{score}\n")
    if void:
        (d / "result.txt.void").write_text("0.0\n")
        (d / "infra.json").write_text(json.dumps({"infra": True, "kind": void,
                                                  "error": f"INFRA: {void}: x"}))
    if crash:
        (d / "crash.json").write_text("{}")
    (d / "traj.jsonl").write_text("")
    for k in range(pngs):
        (d / f"step_{k}.png").write_bytes(b"x")
    return d


def test_the_benchmark_resolves_its_hooks_with_the_block() -> None:
    h = get("osworld-v2").evolve_hooks({"name": "osworld-v2", "options": {"env_gate_python": "/fx/py"}})
    assert isinstance(h, OSWorldEvolveHooks) and isinstance(h, EvolveHooks)
    assert h.lane_scope("env") == {"allow": ["env/"], "tree": "harness", "python": "/fx/py"}
    assert get("osworld-v2").evolve_hooks().lane_scope("env") == {"allow": ["env/"], "tree": "harness"}


def test_every_hook_is_overridden() -> None:
    names = [n for n, v in vars(EvolveHooks).items() if callable(v) and not n.startswith("_")]
    assert names and all(getattr(OSWorldEvolveHooks, n) is not getattr(EvolveHooks, n) for n in names)


def test_sample_scores_reads_result_txt_and_marks_void_and_crash(tmp_path) -> None:
    _episode(tmp_path, "073__s1", score=1.0)
    _episode(tmp_path, "073__s2", score=0.0, crash=True)
    _episode(tmp_path, "073__s3", void="state-cookie-missing")
    _episode(tmp_path, "018__s1", score=0.5)
    (tmp_path / "copy" / "073__s1").mkdir(parents=True)
    (tmp_path / "copy" / "073__s1" / "result.txt").write_text("0.0\n")    # the tasks/ copy wins
    h = OSWorldEvolveHooks()
    assert h.sample_scores(tmp_path) == {"018": [0.5], "073": [1.0, 0.0]}
    rows = h.sample_scores(tmp_path, samples=True)["073"]
    assert [(r["sample"], r["score"], r["void"], r["crash"]) for r in rows] == [
        ("073__s1", 1.0, None, False), ("073__s2", 0.0, None, True),
        ("073__s3", None, "state-cookie-missing: x", False)]
    assert rows[0]["trace"].endswith("tasks/073__s1/traj.jsonl")
    assert h.base_task_id("073__s4") == "073"


def test_run_identity(tmp_path) -> None:
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "evolvee_checkout.txt").write_text("repo x\nHEAD=" + "a" * 40 + "\n")
    h = OSWorldEvolveHooks()
    assert h.run_identity(job_dir=tmp_path) == {"commit": "a" * 40}
    assert h.run_identity(job_dir=tmp_path / "none") == {}
    cfg = {"model": {"name": "m"}, "agent": {"name": "opengcua"},
           "benchmark": {"options": {"model": "m", "effort": "max", "tree": "/ignored"}}}
    line = h.run_identity(config=cfg)["protocol"]
    assert line.startswith("protocol run_model=m harness=opengcua model=m thinking=None")
    assert "effort=max" in line and "tree" not in line


def test_lane_scopes() -> None:
    h = OSWorldEvolveHooks({"options": {"code_lane_deny": ["harness/agentpkg/"]}})
    assert h.lane_scope("code") == {"allow": ["harness/"], "deny": ["harness/agentpkg/"]}
    assert OSWorldEvolveHooks().lane_scope("code")["deny"] == ["harness/opengcua/"]
    assert h.lane_scope("other") is None


def test_edit_lint_renders_reasons_and_details_like_the_plugin(monkeypatch) -> None:
    from beagle.benchmarks.osworld_v2 import edit_lint as el
    monkeypatch.setattr(el, "lint_diff", lambda diff: ["harness/a.py: hard-coded task id 073"])
    monkeypatch.setattr(el, "lint_skill_copy", lambda diff, instr: (
        ["memory/calc/SKILL.md: copies claimed instruction text (1 n-gram(s))"],
        ["memory/calc/SKILL.md: n-gram 'a b c d' from claimed task 073"]))
    monkeypatch.setattr(el, "_task_instruction", lambda t: "from the task file")
    seen = {}
    monkeypatch.setattr(el, "lint_env", lambda diff, patches: seen.setdefault("env", ["env/x.patch: bad"]))
    out = OSWorldEvolveHooks().edit_lint("diff --git a/memory/x b/memory/x\n+++ b/memory/x\n+y\n", {"073": ""})
    reasons = list(dict.fromkeys(f"{v.file}: {v.pattern}" if v.file else v.pattern for v in out))
    assert reasons == ["harness/a.py: hard-coded task id 073",
                       "memory/calc/SKILL.md: copies claimed instruction text (1 n-gram(s))"]
    assert [f"{v.file}: {v.line}" for v in out if v.line] == [
        "memory/calc/SKILL.md: n-gram 'a b c d' from claimed task 073"]
    assert "env" not in seen                                   # no env/ path in the diff
    OSWorldEvolveHooks().edit_lint("diff --git a/env/x.patch b/env/x.patch\n+++ b/env/x.patch\n+z\n", {})
    assert seen["env"]


def test_edit_lint_warn_only_is_the_anchor_pass(monkeypatch) -> None:
    from beagle.benchmarks.osworld_v2 import edit_lint as el
    monkeypatch.setattr(el, "warn_skill_anchors", lambda diff, claimed_tasks: [f"anchor {claimed_tasks}"])
    out = OSWorldEvolveHooks().edit_lint("+x", {"073": "t"}, warn_only=True)
    assert [v.pattern for v in out] == ["anchor ['073']"]


def test_claimed_instructions_and_related_apps_read_the_task_file(tmp_path) -> None:
    tree = tmp_path / "osw"
    files = tree / "evaluation_examples" / "task_class"
    files.mkdir(parents=True)
    (files / "task_073.py").write_text(
        "class Task073(BaseTask):\n    instruction = \"Open the calc file.\"\n"
        "    related_apps = ['calc']\n")
    h = OSWorldEvolveHooks({"options": {"tree": str(tree)}})
    assert h.claimed_instructions(["073", "999"]) == {"073": "Open the calc file.", "999": ""}
    assert h.related_apps("073") == ["calc"]


def test_env_gate_refuses_a_patch_that_does_not_apply(tmp_path) -> None:
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness" / "a.py").write_text("x = 1\n")
    patches = tmp_path / "env"
    patches.mkdir()
    h = OSWorldEvolveHooks()
    assert h.env_gate(tmp_path, patches) is None                          # nothing to apply
    (patches / "001.patch").write_text(
        "--- a/harness/missing.py\n+++ b/harness/missing.py\n@@ -1 +1 @@\n-old\n+new\n")
    assert "001.patch failed" in (h.env_gate(tmp_path, patches) or "")



#: A synthetic eval.log with the 068 pattern (no real log text, no cookie ids): the grader's
#: state-cookie line plus VM-connection ERROR lines around it.
_COOKIE = "[2026-01-01 00:00:00,0 ERROR getters/1-EnvProcess-1] [GET_STATE_WITH_COOKIE] Cookie file not found: <cookie>\n"
_SETUP = "[2026-01-01 00:00:01,0 ERROR setup/1-EnvProcess-1] Attempt 1: BrowserType.connect_over_cdp: socket hang up\n"
_RUN = "[2026-01-01 00:00:02,0 ERROR python/1-EnvProcess-1] Failed to execute command.\n"


def test_classify_infra_is_void_grade_only(tmp_path) -> None:
    """The 068 pattern (state cookie missing, VM-connection errors around it) classifies as
    state-cookie-missing; VM-connection errors alone are a display signal, so None."""
    h = OSWorldEvolveHooks()
    cookie = _episode(tmp_path, "068__s0", score=0.0)
    (cookie / "eval.log").write_text(_SETUP + _RUN + _COOKIE + _RUN)
    assert h.classify_infra(cookie) == "state-cookie-missing"
    vm_only = _episode(tmp_path, "068__s1", score=0.0)
    (vm_only / "eval.log").write_text(_SETUP + _RUN + _RUN)
    assert h.classify_infra(vm_only) is None
    assert h.classify_infra(_episode(tmp_path, "068__s2", score=1.0)) is None


def test_classify_infra_precedence(tmp_path) -> None:
    """infra.json kind (runner exception) first, then the eval.log state cookie, then crash.json."""
    import json as _json
    h = OSWorldEvolveHooks()
    d = _episode(tmp_path, "070__s0", score=0.0)
    (d / "eval.log").write_text(_SETUP + _RUN + _COOKIE)
    (d / "infra.json").write_text(_json.dumps({"kind": "vm-boot-timeout", "error": "INFRA: vm-boot-timeout: x"}))
    assert h.classify_infra(d) == "vm-boot-timeout"


def test_display_signals_ride_on_the_sample_rows(tmp_path) -> None:
    h = OSWorldEvolveHooks()
    vm_only = _episode(tmp_path, "068__s1", score=0.0)
    (vm_only / "eval.log").write_text(_SETUP + _RUN)
    rows = {r["sample"]: r for r in h.sample_scores(tmp_path, samples=True)["068"]}
    assert rows["068__s1"]["signals"] == ["vm-connection"] and rows["068__s1"]["void"] is None


def test_after_eval_drops_pngs_only_when_adjudicated(tmp_path, caplog) -> None:
    d = _episode(tmp_path, "073__s1", score=1.0, pngs=3)
    skill = d / "skill_inject.json"
    skill.write_text(json.dumps({"injected": ["calc"]}))
    h = OSWorldEvolveHooks()
    with caplog.at_level("INFO", logger="beagle.benchmarks.osworld_v2"):
        h.after_eval(tmp_path, stage="mini_eval", canary_tasks=["073", "018"])
    assert len(list(d.glob("step_*.png"))) == 3
    assert "canary 073 skill_inject=calc" in caplog.text and "canary 018 skill_inject=none" in caplog.text
    h.after_eval(tmp_path, stage="adjudicated")
    assert [p.name for p in d.glob("step_*.png")] == ["step_2.png"]


def test_proposer_traces_unknown_block_is_empty() -> None:
    assert OSWorldEvolveHooks().proposer_traces("nope", instructions={}, record={}) == ""


def test_repair_traces_record_pieces(tmp_path, monkeypatch) -> None:
    from beagle.benchmarks.osworld_v2 import edit_lint as el
    traj = _episode(tmp_path, "073__s1", score=0.0) / "traj.jsonl"
    monkeypatch.setattr(el, "_load_steps", lambda p: [{"step": 1}])
    monkeypatch.setattr(el, "_fit_sample", lambda *a, **k: ("#### task 073\nbody", False))
    record: dict = {}
    text = OSWorldEvolveHooks().proposer_traces(
        "repair", instructions={"073": "i"}, record=record, tasks=["073"],
        child_rows={"073": [("073", "073__s1", 0.0, str(traj))]}, base_rows={"073": []})
    assert text == "#### repair task 073 CHILD-FAILED sample 073__s1\nbody"
    assert record["pieces"] == [{"task": "073", "traj": str(traj)}]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_checkout_candidate_fast_forwards_only(tmp_path) -> None:
    from beagle.benchmarks.osworld_v2.regate import checkout_candidate
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    for name in ("a", "b"):
        (repo / name).write_text(name)
        _git(repo, "add", name)
        _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", name)
    tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "reset", "-q", "--hard", "HEAD~1")
    assert checkout_candidate(repo, tip) == (True, tip)
    ok, why = checkout_candidate(repo, "f" * 40)
    assert not ok and "is not a commit" in why


@pytest.mark.parametrize("raw,want", [
    ({"evolvee": {"harness": {"source": {"repo": "/fx/r.git"}}},
      "data": [{"options": {"env_gate_python": "/fx/py", "python": "/fx/other"}}]}, ("/fx/r.git", "/fx/py")),
    ({"evolvee": {"harness": {"source": {"dir": "/fx/co"}}}, "data": [{"options": {"python": "/fx/p"}}]},
     ("/fx/co", "/fx/p")),
])
def test_regate_paths_come_from_the_config(raw, want) -> None:
    from beagle.benchmarks.osworld_v2.regate import evolvee_paths
    repo, python = evolvee_paths(raw)
    assert (str(repo), python) == want


def test_drop_intermediate_pngs_counts(tmp_path) -> None:
    _episode(tmp_path, "a__s1", score=1.0, pngs=4)
    assert hooks_mod.drop_intermediate_pngs(tmp_path) == 3
    assert hooks_mod.drop_intermediate_pngs(tmp_path / "missing") == 0
