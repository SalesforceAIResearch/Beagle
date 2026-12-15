"""Re-run only the env gate for one stored node: ``python -m beagle.benchmarks.osworld_v2.regate``.

Uses the node's stored mini-eval canary rows and the env lane's reproduction tests on the parent
and node trees. No proposer and no new episodes. ``--candidate <commit>`` gates that commit in
place of the node's own (it must fast-forward from the parent: osworld-v2's
``_checkout_candidate``). A KEEP moves the node's branch to the gated commit in the evolvee repo.

Paths come from the campaign config: the evolvee repo is ``evolvee.harness.source.repo`` (else
``.dir``); the interpreter for the repro tests is the first data block's
``options.env_gate_python``, else its ``options.python``, else this interpreter.

osworld-v2 had this as the core CLI ``beagle regate`` with fixed host paths; it is a plugin
module here and has no core CLI entry.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def checkout_candidate(checkout: str | Path, sha: str) -> tuple[bool, str]:
    """Fast-forward ``checkout`` to an existing commit (osworld-v2 ``_checkout_candidate``).
    (ok, full sha or the reason it failed)."""
    resolved = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--verify", sha + "^{commit}"],
                              capture_output=True, text=True)
    if resolved.returncode != 0:
        return False, f"candidate {sha[:12]} is not a commit"
    full = resolved.stdout.strip()
    merged = subprocess.run(["git", "-C", str(checkout), "merge", "--ff-only", full],
                            capture_output=True, text=True)
    if merged.returncode != 0:
        detail = (merged.stderr or merged.stdout or "").strip()
        return False, f"candidate {full[:12]} did not fast-forward: {detail[:200]}"
    return True, full


def evolvee_paths(raw: dict) -> tuple[Path | None, str]:
    """(evolvee repo, repro interpreter) from a campaign config dict."""
    role = raw.get("evolvee") or raw.get("agent") or {}
    source = ((role.get("harness") or {}).get("source") or role.get("source") or {})
    repo = str(source.get("repo") or source.get("dir") or "").strip()
    data = raw.get("data") or []
    block = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
    options = block.get("options") or {}
    python = str(options.get("env_gate_python") or options.get("python") or "").strip()
    return (Path(repo).expanduser() if repo else None), python


def _run(python: str, test: Path, harness: Path) -> int:
    try:
        proc = subprocess.run([python, str(test), str(harness)], capture_output=True, text=True,
                              timeout=60)
    except subprocess.TimeoutExpired:
        return 124
    return int(proc.returncode)


def _record(con: sqlite3.Connection, node: sqlite3.Row, outcome: sqlite3.Row, node_sha: str,
            outcome_name: str, status: str, reason: str, *, keep: bool, repo: Path) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    con.execute("UPDATE iteration_outcomes SET outcome = ?, reason = ?, reverted = 0, "
                "reverted_shas_json = '[]', updated_at = ? WHERE id = ?",
                (outcome_name, reason, now, outcome["id"]))
    try:
        notes = json.loads(node["notes"] or "{}")
    except json.JSONDecodeError:
        notes = {}
    notes = notes if isinstance(notes, dict) else {}
    notes["regate"] = reason
    if keep:
        con.execute("UPDATE nodes SET status = ?, commit_sha = ?, commits_json = ?, notes = ?, "
                    "updated_at = ? WHERE id = ?",
                    (status, node_sha, json.dumps([node_sha]), json.dumps(notes), now, node["id"]))
        if node["branch_name"]:
            subprocess.run(["git", "-C", str(repo), "update-ref", f"refs/heads/{node['branch_name']}",
                            node_sha], check=False, capture_output=True)
    else:
        con.execute("UPDATE nodes SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
                    (status, json.dumps(notes), now, node["id"]))
    con.commit()


def regate(config: str | Path, node_id: str, *, candidate: str | None = None, out=print) -> int:
    """The env re-gate of ``node_id``; prints one line per step and ``verdict KEEP|REJECT|GATE_ERROR``.
    Returns 1 when the node cannot be located, else 0."""
    from beagle.benchmarks.osworld_v2.env_apply import EnvPatchError, apply_env_patches
    from beagle.cli._canonical import build_evolution, load

    raw = load(str(config))
    _cfg, run_dir, run_name = build_evolution(raw)
    db = Path(run_dir) / "self_evolve" / run_name / "state.db"
    if not db.is_file():
        out(f"regate: state.db missing at {db}")
        return 1
    repo, python = evolvee_paths(raw)
    if repo is None or not repo.exists():
        out("regate: evolvee.harness.source.repo (the evolvee repo) is not set or missing")
        return 1
    python = python if python and Path(python).is_file() else sys.executable
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    scratch = Path(tempfile.mkdtemp(prefix="regate-src-"))
    trees = {"parent": Path(tempfile.mkdtemp(prefix="regate-parent-")),
             "node": Path(tempfile.mkdtemp(prefix="regate-node-"))}
    added: list[Path] = []
    try:
        node = con.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if node is None:
            out(f"regate: node {node_id} not found")
            return 1
        outcome = con.execute("SELECT * FROM iteration_outcomes WHERE node_id = ? "
                              "ORDER BY iteration DESC LIMIT 1", (node_id,)).fetchone()
        if outcome is None:
            out(f"regate: no iteration outcome for {node_id}")
            return 1
        parent = con.execute("SELECT * FROM nodes WHERE id = ?", (node["parent_id"],)).fetchone()
        shas = json.loads(outcome["committed_shas_json"] or "[]")
        node_sha = shas[0] if shas else (node["commit_sha"] or "")
        parent_sha = (parent["commit_sha"] if parent else "") or ""
        if not node_sha or not parent_sha:
            out("regate: missing parent or node commit")
            return 1

        canaries = json.loads(outcome["canary_tasks_json"] or "[]")
        rewards = json.loads(outcome["canary_rewards_json"] or "{}")
        failed = json.loads(outcome["failed_canaries_json"] or "[]")
        canary_hold = bool(canaries) and not failed
        for task in canaries:
            reward = rewards.get(task)
            out(f"canary {task} reward={reward} failed={task in failed}")
            if reward is None or float(reward) <= 0.99:
                canary_hold = False
        if not canaries:
            out("canary none")
        out(f"canary result: {'hold' if canary_hold else 'regressed'}")

        def gate_error(reason: str) -> int:
            out(reason)
            _record(con, node, outcome, node_sha, "gate_error", "unevaluated", reason, keep=True, repo=repo)
            out("verdict GATE_ERROR")
            return 0

        for name, sha in (("parent", parent_sha), ("node", parent_sha if candidate else node_sha)):
            dest = scratch / name
            proc = subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(dest), sha],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                return gate_error(f"env gate error: worktree {sha[:12]} {(proc.stderr or '')[:200]}")
            added.append(dest)
        if candidate:
            ok, got = checkout_candidate(scratch / "node", candidate)
            if not ok:
                return gate_error(f"env gate error: {got}")
            node_sha = got
            out(f"candidate {node_sha[:12]} fast-forwards from the parent")
        for name in ("parent", "node"):
            harness = scratch / name / "harness"
            if not harness.is_dir():
                return gate_error("env gate error: harness tree missing")
            shutil.copytree(harness, trees[name] / "harness")
        try:
            apply_env_patches(trees["parent"], scratch / "parent" / "env")
            apply_env_patches(trees["node"], scratch / "node" / "env")
        except EnvPatchError as exc:
            return gate_error(f"env gate error: {exc}")
        tests = sorted((scratch / "node" / "env").glob("test_*.py"))
        if not tests:
            return gate_error("env gate error: no env/test_*.py")
        repro_ok, reason = True, ""
        for test in tests:
            parent_code = _run(python, test, trees["parent"] / "harness")
            node_code = _run(python, test, trees["node"] / "harness")
            out(f"repro parent {test.name} exit={parent_code}")
            out(f"repro node {test.name} exit={node_code}")
            if parent_code not in (1, 124):
                return gate_error(f"env gate error: parent exit {parent_code} is not a reproduction")
            if node_code != 0:
                repro_ok = False
                if node_code not in (1, 124):
                    return gate_error(f"env gate error: node exit {node_code}")
                reason = f"env repro failed: node exit {node_code}"
        if canary_hold and repro_ok:
            _record(con, node, outcome, node_sha, "kept", "kept",
                    "regate keep: canaries hold and the reproduction passed", keep=True, repo=repo)
            out("verdict KEEP")
        else:
            reason = (reason or "env repro failed") if canary_hold else f"canary regressed: {failed}"
            _record(con, node, outcome, node_sha, "rejected", "no_change", reason, keep=False, repo=repo)
            out("verdict REJECT")
        return 0
    finally:
        for dest in added:
            subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(dest)],
                           capture_output=True, text=True)
        shutil.rmtree(scratch, ignore_errors=True)
        for path in trees.values():
            shutil.rmtree(path, ignore_errors=True)
        con.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m beagle.benchmarks.osworld_v2.regate",
                                     description="Re-run only the env gate for one stored node.")
    parser.add_argument("--config", required=True, help="the campaign config")
    parser.add_argument("--node", required=True, help="node id to regate")
    parser.add_argument("--candidate", default=None,
                        help="gate this commit instead of the node's (must fast-forward from the parent)")
    args = parser.parse_args(argv)
    return regate(args.config, args.node, candidate=args.candidate)


if __name__ == "__main__":
    raise SystemExit(main())
