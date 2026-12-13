"""OSWorld-V2's answers to DarwinX's seams (:class:`beagle.benchmarks.base.EvolveHooks`).

DarwinX core never imports this package; it resolves ``OSWorldV2.evolve_hooks(block)`` from the
campaign's ``benchmark`` block and calls these methods. Each method is the plugin code osworld-v2
called inline from its pipeline (named per method). Paths come from the benchmark options
(``options.tree``: the OSWorld-V2 checkout; ``options.env_gate_python``: the interpreter for the
env lane's repro tests; ``options.code_lane_deny``: the code lane's protected prefixes).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from beagle.benchmarks.base import EvolveHooks, LintViolation
from beagle.benchmarks.osworld_v2 import scores

LOG = logging.getLogger("beagle.benchmarks.osworld_v2")

#: The model, the agent and these benchmark options must match for a stored job to stand in
#: for a campaign's baseline (``baseline_from``), byte for byte (osworld-v2 PROTOCOL_OPTION_KEYS).
PROTOCOL_OPTION_KEYS = (
    "model", "thinking", "no_thinking", "effort", "max_steps", "agentic_max_turns",
    "agentic_wallclock_budget_s", "memory_enabled", "memory_dir", "agent",
)
#: The code lane may not change the evolvee's own agent package (osworld-v2:
#: ``git reset -- harness/opengcua`` after staging a code node).
DEFAULT_CODE_LANE_DENY = ("harness/opengcua/",)


def _violations(kind: str, reasons: list[str], details: list[str] = ()) -> list[LintViolation]:
    """Plugin ``"path: message"`` reasons and details as LintViolations whose
    ``f"{file}: {pattern}"`` / ``f"{file}: {line}"`` render back to the same strings."""
    out: list[LintViolation] = []
    first: dict[str, str] = {}
    for reason in reasons:
        path, sep, rest = str(reason).partition(": ")
        if sep and "/" in path and " " not in path:
            out.append(LintViolation(kind=kind, pattern=rest, file=path))
            first.setdefault(path, rest)
        else:
            out.append(LintViolation(kind=kind, pattern=str(reason)))
    for detail in details:
        path, sep, rest = str(detail).partition(": ")
        if sep and path in first:
            out.append(LintViolation(kind=kind, pattern=first[path], file=path, line=rest))
        elif out:
            out.append(LintViolation(kind=kind, pattern=out[0].pattern, file=out[0].file,
                                     line=str(detail)))
    return out


def _touches(diff_text: str, prefix: str) -> bool:
    return any(line.startswith(f"+++ b/{prefix}") or line.startswith(f"diff --git a/{prefix}")
               for line in (diff_text or "").splitlines())


class OSWorldEvolveHooks(EvolveHooks):
    """Every :class:`EvolveHooks` method, for the OSWorld-V2 benchmark.

    ``block``: the campaign's benchmark block (``options`` read here). None (e.g. a direct
    ``OSWorldV2().evolve_hooks()``) leaves every option unset: task-file readers then find no
    task files, and the env lane has no repro interpreter.
    """

    def __init__(self, block: dict | None = None) -> None:
        self.block = dict(block or {})
        self.options = dict(self.block.get("options") or {})
        tree = str(self.options.get("tree") or "").strip()
        if tree:
            from beagle.benchmarks.osworld_v2.edit_lint import configure_tree
            configure_tree(tree)

    # --- Layer-2 edit lint ------------------------------------------------------------------

    def edit_lint(self, diff_text: str, claimed_instructions: dict[str, str], *,
                  warn_only: bool = False) -> list[LintViolation]:
        """osworld-v2 ``guarded_edit_scans`` (``edit_lint.lint_diff``), ``_env_edit_lint``
        (``lint_env``, for a diff that touches ``env/``) and ``_skill_copy_lint``
        (``lint_skill_copy`` against the claimed instructions, a blank one read from the task
        file). ``warn_only``: ``warn_skill_anchors`` (reported, never a reject)."""
        from beagle.benchmarks.osworld_v2 import edit_lint as el
        diff = diff_text or ""
        if warn_only:
            found = el.warn_skill_anchors(diff, claimed_tasks=list(claimed_instructions or {}))
            return [LintViolation(kind="skill_anchor", pattern=str(w)) for w in found]
        instructions = {str(t): str(text or "") or str(el._task_instruction(str(t)) or "")
                        for t, text in (claimed_instructions or {}).items()}
        out = _violations("edit_lint", list(el.lint_diff(diff) or []))
        if _touches(diff, "env/"):
            out += _violations("env_lint", list(el.lint_env(diff, []) or []))
        reasons, details = el.lint_skill_copy(diff, instructions)
        return out + _violations("skill_copy", list(reasons), list(details))

    def lint_rules_text(self, parent_tree: str | Path) -> str:
        """osworld-v2 ``_lint_rules_text``: ``edit_lint.lint_rules_block`` (the inherited-hit
        block is DarwinX's own R40 text)."""
        from beagle.benchmarks.osworld_v2.edit_lint import lint_rules_block
        return lint_rules_block()

    def related_apps(self, task_id: str) -> list[str]:
        """``edit_lint.related_apps``: the task file's ``related_apps``."""
        from beagle.benchmarks.osworld_v2.edit_lint import related_apps
        return list(related_apps(str(task_id)) or [])

    def claimed_instructions(self, task_ids: list[str]) -> dict[str, str]:
        """osworld-v2 ``_stop_for_missing_instruction``: each task's instruction from its task
        file (``edit_lint._task_instruction``), never from a trajectory."""
        from beagle.benchmarks.osworld_v2.edit_lint import _task_instruction
        return {str(t): str(_task_instruction(str(t)) or "") for t in task_ids}

    # --- scores and infra -------------------------------------------------------------------

    def classify_infra(self, sample_dir: str | Path) -> str | None:
        """The episode's void-grade infra kind, else None (``zero_table.infra_pattern``): its
        ``infra.json`` kind (runner exception), then ``episode_infra.eval_log_infra``
        (``state-cookie-missing``, what R61 voids), then the infra classifier on ``crash.json``.
        Never a display-only signal: R69 ``vm-connection`` is a ``signals`` entry of the
        ``sample_scores(samples=True)`` rows, as in osworld-v2."""
        from beagle.benchmarks.osworld_v2.zero_table import infra_pattern
        return infra_pattern(Path(sample_dir))

    def sample_scores(self, job_dir: str | Path, *, samples: bool = False) -> dict[str, list]:
        """``result.txt`` per episode (:mod:`.scores`); ``samples=True`` adds the voided episodes
        (``result.txt.void`` + ``infra.json``), marks ``crash.json`` episodes and lists each
        episode's display-only ``signals`` (R69 ``episode_infra.display_signals``)."""
        return scores.sample_rows(job_dir) if samples else scores.scores_from_job(job_dir)

    def base_task_id(self, task_id: str) -> str:
        """``seen.base_task``: ``073__s4`` -> ``073``."""
        return scores.base_task(task_id)

    def run_identity(self, *, job_dir: str | Path | None = None,
                     config: dict | None = None) -> dict[str, str]:
        """osworld-v2 ``baseline_from.job_commit`` (the ``HEAD=`` of ``evolvee_checkout.txt``)
        and ``protocol_line`` (:data:`PROTOCOL_OPTION_KEYS`)."""
        out: dict[str, str] = {}
        if job_dir is not None:
            for path in (Path(job_dir) / "native" / "evolvee_checkout.txt",
                         Path(job_dir) / "evolvee_checkout.txt"):
                try:
                    match = re.search(r"HEAD=([0-9a-f]{7,40})", path.read_text(encoding="utf-8"))
                except OSError:
                    continue
                if match:
                    out["commit"] = match.group(1)
                    break
        if config is not None:
            model = ((config.get("model") or {}).get("name")) or ""
            harness = ((config.get("agent") or {}).get("name")) or ""
            options = ((config.get("benchmark") or {}).get("options")) or {}
            parts = [f"run_model={model}", f"harness={harness}"]
            parts += [f"{key}={options.get(key)}" for key in PROTOCOL_OPTION_KEYS]
            out["protocol"] = "protocol " + " ".join(parts)
        return out

    # --- proposer evidence ------------------------------------------------------------------

    def tasks_report(self, **ctx: Any) -> dict:
        """osworld-v2 ``tasks_report.build`` (TASKS.json): roles, status, parent and held-out
        means, related apps, and the root's SEEN.json column."""
        from beagle.benchmarks.osworld_v2 import seen as seen_mod
        from beagle.benchmarks.osworld_v2 import tasks_report as tr
        parent_of = ctx.get("parent_scores_of")

        def parent_scores_of(task: str) -> tuple[list[float], str]:
            got = parent_of(task) if parent_of else []
            if isinstance(got, tuple):
                return list(got[0] or []), str(got[1] or "")
            return list(got or []), ""

        repo = str(ctx.get("repo") or "")
        root_commit = str(ctx.get("root_commit") or "")
        results_root = ctx.get("results_root")
        heldout_jobs = (tr.lineage_heldout_jobs(Path(results_root), root_commit, repo)
                        if results_root and root_commit and repo else [])
        try:
            seen_data = seen_mod.load(repo) if repo else {}
        except Exception:  # noqa: BLE001 — the seen column is best effort
            seen_data = {}
        return tr.build(claimed=ctx.get("claimed") or [], canaries=ctx.get("canaries") or [],
                        heldout=ctx.get("heldout") or [], teachers=ctx.get("teachers") or [],
                        parent_scores_of=parent_scores_of, heldout_jobs=heldout_jobs,
                        seen_data=seen_data, apps_of=self.related_apps,
                        extra_tasks=ctx.get("extra_tasks") or [])

    def proposer_traces(self, block: str, **ctx: Any) -> str:
        """osworld-v2's trace renderers: ``teacher`` (``render_skill_teacher_block`` +
        ``select_skill_teachers``), ``failing`` (``assemble_failing_traces``, header check
        ``assert_headers``), ``self_contrast`` (``assemble_self_contrast``), ``repair``
        (``_repair_block``'s trace part) and ``trace_stats`` (``format_trace_stats``)."""
        from beagle.benchmarks.osworld_v2 import edit_lint as el
        record = ctx.get("record")
        record = record if isinstance(record, dict) else {}
        instructions = dict(ctx.get("instructions") or {})
        if block == "teacher":
            claimed = list(ctx.get("claimed") or [])
            rows = teacher_rows(ctx.get("rows") or [], ctx.get("corpus"))
            self_only = bool(ctx.get("self_only", True))
            exclude = list(ctx.get("exclude") or [])
            text, ids = el.render_skill_teacher_block(claimed, rows, self_only=self_only,
                                                      instructions=instructions, exclude=exclude)
            chosen = el.select_skill_teachers(claimed, rows, self_only=self_only, exclude=exclude)
            wanted = set(ids)
            record["tasks"] = list(ids)
            record["files"] = [(row[0], str(row[3])) for row in chosen if row[0] in wanted]
            return text
        if block == "failing":
            text, pieces = el.assemble_failing_traces(list(ctx.get("rows") or []),
                                                      instructions=instructions,
                                                      task_order=ctx.get("task_order"))
            el.assert_headers(text, pieces)
            record["pieces"] = pieces
            return text
        if block == "self_contrast":
            text, pieces = el.assemble_self_contrast(list(ctx.get("pairs") or []),
                                                     instructions=instructions)
            record["pieces"] = pieces
            return text
        if block == "repair":
            return self._repair_traces(ctx, record, instructions)
        if block == "trace_stats":
            return el.format_trace_stats(
                str(ctx.get("failing_text") or ""), list(ctx.get("failing_pieces") or []),
                prompt_bytes=int(ctx.get("prompt_bytes") or 0), usage=dict(ctx.get("usage") or {}),
                teacher_tasks=list(ctx.get("teacher_tasks") or []),
                contrast_text=str(ctx.get("contrast_text") or ""),
                contrast_pieces=list(ctx.get("contrast_pieces") or []),
                contrast_no_pair=dict(ctx.get("contrast_no_pair") or {}))
        return ""

    @staticmethod
    def _repair_traces(ctx: dict, record: dict, instructions: dict) -> str:
        """osworld-v2 ``_repair_block``: per broken task, up to two failing child samples
        (CHILD-FAILED) and one passing base sample (BASE-PASSED), 6000 characters each."""
        from beagle.benchmarks.osworld_v2.edit_lint import _fit_sample, _load_steps, _score_text
        parts: list[str] = []
        pieces: list[dict] = []
        child_rows, base_rows = dict(ctx.get("child_rows") or {}), dict(ctx.get("base_rows") or {})
        for task in list(ctx.get("tasks") or []):
            for label, rows in (("CHILD-FAILED", child_rows.get(task) or []),
                                ("BASE-PASSED", base_rows.get(task) or [])):
                for row in rows:
                    _t, sample, reward, traj = row[:4]
                    steps = _load_steps(Path(traj)) if Path(traj).is_file() else []
                    if not steps:
                        continue
                    text, _trim = _fit_sample(task, sample, _score_text(float(reward), Path(traj)),
                                              str(instructions.get(task, "")), steps, char_cap=6000)
                    head = f"#### repair task {task} {label} sample {sample}"
                    parts.append(head + text[text.index("\n"):] if "\n" in text else head)
                    pieces.append({"task": task, "traj": str(traj)})
        record["pieces"] = pieces
        return "\n\n".join(parts)

    # --- lanes ------------------------------------------------------------------------------

    def lane_scope(self, lane: str) -> dict | None:
        """The OSWorld evolvee layout: the code lane edits ``harness/`` minus
        ``options.code_lane_deny`` (default: the agent package); the env lane edits ``env/``
        (patches applied to ``harness/``, repro tests run by ``options.env_gate_python``)."""
        if lane == "code":
            deny = self.options.get("code_lane_deny")
            return {"allow": ["harness/"],
                    "deny": [str(p) for p in (deny if deny is not None else DEFAULT_CODE_LANE_DENY)]}
        if lane == "env":
            scope = {"allow": ["env/"], "tree": "harness"}
            python = str(self.options.get("env_gate_python") or "").strip()
            if python:
                scope["python"] = python
            return scope
        return None

    def env_gate(self, repo_root: str | Path, patch_dir: str | Path) -> str | None:
        """osworld-v2 ``_apply_env_patches``: ``env_apply.apply_env_patches`` (rewrite
        ``harness_agentic/`` to ``harness/``, then ``patch -p1``); a failed patch refuses."""
        from beagle.benchmarks.osworld_v2.env_apply import EnvPatchError, apply_env_patches
        try:
            apply_env_patches(Path(repo_root), Path(patch_dir))
        except EnvPatchError as exc:
            return str(exc)
        return None

    # --- housekeeping -----------------------------------------------------------------------

    def after_eval(self, job_dir: str | Path, **ctx: Any) -> None:
        """osworld-v2 ``_log_canary_skills`` (``stage="mini_eval"``: which skills each canary
        episode injected, from ``skill_inject.json``) and ``_drop_intermediate_pngs``
        (``stage="adjudicated"``: every ``step_*.png`` but the last in each directory)."""
        stage = ctx.get("stage")
        if stage == "mini_eval":
            for task, skills in canary_skills(job_dir, ctx.get("canary_tasks") or []).items():
                LOG.info("canary %s skill_inject=%s", task, ",".join(skills) or "none")
        elif stage == "adjudicated":
            removed = drop_intermediate_pngs(job_dir)
            if removed:
                LOG.info("dropped %d intermediate step pngs in %s", removed, job_dir)


def teacher_rows(rows, corpus) -> list[tuple]:
    """The curated teacher index rows, then the harvested ones (``harvest.tsv`` beside the
    index; osworld-v2 ``corpus_rows``, R26)."""
    out = list(rows or [])
    if corpus:
        from beagle.benchmarks.osworld_v2.harvest import HARVEST_NAME, harvest_rows
        out.extend(harvest_rows(Path(corpus).expanduser().parent / HARVEST_NAME))
    return out


def canary_skills(job_dir, canary_tasks) -> dict[str, list[str]]:
    """canary task -> the SKILL names its episodes injected (``skill_inject.json`` ``injected``)."""
    found: dict[str, list[str]] = {}
    root = Path(job_dir) if job_dir else None
    if root is not None and root.is_dir():
        for path in root.rglob("skill_inject.json"):
            try:
                payload = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            base = scores.base_task(path.parent.name)
            for name in list((payload or {}).get("injected") or []):
                if name not in found.setdefault(base, []):
                    found[base].append(name)
    return {scores.base_task(t): found.get(scores.base_task(t), []) for t in canary_tasks}


def drop_intermediate_pngs(job_dir) -> int:
    """Remove every ``step_*.png`` but the last (by name) in each directory under ``job_dir``."""
    root = Path(job_dir) if job_dir else None
    if root is None or not root.is_dir():
        return 0
    removed = 0
    for directory in [root, *root.rglob("*")]:
        if not directory.is_dir():
            continue
        pngs = sorted(p for p in directory.iterdir()
                      if p.is_file() and p.suffix == ".png" and "step_" in p.name)
        for path in pngs[:-1]:
            path.unlink(missing_ok=True)
            removed += 1
    return removed


__all__ = ["OSWorldEvolveHooks", "PROTOCOL_OPTION_KEYS", "canary_skills", "drop_intermediate_pngs",
           "teacher_rows"]
