"""R61 follow-up: void existing episodes whose eval.log shows an infra failure at grading, and
recompute a node's gate record from the samples that remain.

    python -m beagle.benchmarks.osworld_v2.void_infra RESULTS_ROOT                 # dry run: list
    python -m beagle.benchmarks.osworld_v2.void_infra RESULTS_ROOT --apply         # void them
    python -m beagle.benchmarks.osworld_v2.void_infra RESULTS_ROOT --gate CAMPAIGN NODE [--apply]

Voiding is the rollout's own R61 step (infra.json + result.txt -> result.txt.void); nothing is
deleted. A campaign with a running iteration is never touched. The recomputed gate record is
written beside the original as iter_<i>_gate.recomputed.txt (the original stays); state.db is
not changed (the lineage history and the repair target read the job's result.txt files, so
they follow the void).
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path


def episode_dirs(results_root: Path) -> list[Path]:
    """Every episode dir (…/tasks/<sample>/eval.log) of every job under the results root."""
    root = Path(results_root)
    patterns = ("*/_evals/_iso/*/runs/*/native/**/tasks/*/eval.log", "*/native/**/tasks/*/eval.log",
                "*/runs/*/native/**/tasks/*/eval.log")
    seen: dict[str, Path] = {}
    for pattern in patterns:
        for log in root.glob(pattern):
            seen.setdefault(str(log.parent.resolve()), log.parent)
    return sorted(seen.values())


def _running_campaigns(results_root: Path) -> set[str]:
    """Result dirs (first path part under the root) whose state.db has a running iteration of a
    pipeline that is still alive (pid on this host, fresh heartbeat; R67: a dead launcher's
    leftover 'running' row does not count)."""
    from beagle.algorithms.darwinx._launch import prepare_import_path
    prepare_import_path()
    from evolve import lineage_history as lh
    out = set()
    for db in Path(results_root).glob("*/self_evolve/*/state.db"):
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            ids = [r[0] for r in conn.execute(
                "SELECT DISTINCT pipeline_id FROM iteration_outcomes WHERE outcome = 'running'")]
            if any(lh._pipeline_alive(conn, pid) for pid in ids):
                out.add(db.relative_to(results_root).parts[0])
            conn.close()
        except sqlite3.Error:
            continue
    return out


def scan(results_root: Path, *, apply: bool = False) -> list[tuple[Path, str, str]]:
    """(episode dir, kind, action) for every matching episode; ``apply`` voids the ones not in a
    campaign with a running iteration."""
    from beagle.benchmarks.osworld_v2 import episode_infra as ei
    root = Path(results_root)
    running = _running_campaigns(root)
    out = []
    for folder in episode_dirs(root):
        kind = ei.eval_log_infra(folder)
        if not kind:
            continue
        if (folder / "infra.json").is_file():
            out.append((folder, kind, "already void"))
            continue
        top = folder.relative_to(root).parts[0]
        if top in running:
            out.append((folder, kind, f"SKIPPED: {top} has a running iteration"))
            continue
        if apply:
            ei.void_eval_log_infra_one(folder, kind)
            out.append((folder, kind, "voided"))
        else:
            out.append((folder, kind, "would void"))
    return out


def signal_scan(results_root: Path) -> list[tuple[Path, str, str]]:
    """R69: (episode dir, display-only kind, score) for every episode with a display signal.
    Nothing is written; these kinds never void a score."""
    from beagle.benchmarks.osworld_v2 import episode_infra as ei
    out = []
    for folder in episode_dirs(Path(results_root)):
        for kind in ei.display_signals(folder):
            score = "none"
            for name in ("result.txt", "result.txt.void"):
                try:
                    score = (folder / name).read_text().strip().split()[0] + ("" if name == "result.txt" else " (void)")
                    break
                except (OSError, IndexError):
                    continue
            out.append((folder, kind, score))
    return out


# --- the gate record from the remaining samples -----------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R61: void grading-infra episodes; recompute a gate record")
    ap.add_argument("results_root")
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    ap.add_argument("--gate", nargs=2, metavar=("CAMPAIGN", "NODE"), help="recompute this node's gate record")
    ap.add_argument("--signals", action="store_true",
                    help="R69: list display-only signals (vm-connection); never voids")
    ap.add_argument("--tolerance", default="fixed", choices=("fixed", "parent_sd"),
                    help="the campaign's gate_tolerance (default: fixed)")
    args = ap.parse_args(argv)
    root = Path(args.results_root)
    if args.signals:
        found = signal_scan(root)
        for folder, kind, score in found:
            print(f"display-only {kind}: score {score} {folder.relative_to(root)}")
        print(f"{len(found)} episode(s) with a display-only signal (never voided)")
        return 0
    hits = scan(root, apply=args.apply)
    for folder, kind, action in hits:
        print(f"{action}: {kind} {folder.relative_to(root)}")
    print(f"{len(hits)} episode(s) match")
    if args.gate:
        from beagle.algorithms.darwinx._launch import prepare_import_path
        from beagle.benchmarks.osworld_v2.hooks import OSWorldEvolveHooks
        prepare_import_path()
        from evolve import gate_recompute as gr
        try:
            path, lines = gr.recompute_gate(root, args.gate[0], args.gate[1], tolerance=args.tolerance,
                                            sample_scores=OSWorldEvolveHooks().sample_scores)
        except LookupError as exc:
            raise SystemExit(str(exc)) from None
        print("\n".join(lines))
        if args.apply:
            print(f"written {gr.write_record(path, lines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
