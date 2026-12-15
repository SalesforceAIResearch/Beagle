"""OSWorld runner ``traj.jsonl`` -> ATIF (``agent/trajectory.json``), best effort, post-job.

Every OSWorld-V2 overlay's episode writes the runner's ``traj.jsonl``: one JSON line per step with
``step_num``, ``action`` (a string or a dict), ``response`` (the model's text), ``reward``,
``done``, ``info`` and, for some overlays, ``action_result``. This module registers one converter
for that format (``osworld-traj``; one per format, not per agent) and writes the result to
``<episode>/agent/trajectory.json``, beside the native files (which are not touched).

What the native trace cannot give: per-step token metrics (the overlays record usage per model
turn, and a turn is not a step), tool-call ids (made up as ``step-<n>``) and screenshots
(``screenshot_file`` is referenced in ``extra``, never inlined). The run's token totals come
from the evolvee adapter's ``episode_usage``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from beagle.benchmarks.trajectory import register_converter

FORMAT = "osworld-traj"
TRAJ_NAME = "traj.jsonl"
LOG = logging.getLogger("beagle.benchmarks.osworld_v2")


def _lines(path: Path) -> list[dict]:
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


@register_converter(FORMAT)
def osworld_traj_to_atif(logs_dir: Path, *, instruction: str, agent_name: str, agent_version: str,
                         model_name: str | None, usage=None):
    """ATIF ``Trajectory`` for the episode in ``logs_dir``, or None without a ``traj.jsonl``.
    ``usage``: the episode's :class:`~beagle.agents.core.usage.Usage` for the final metrics."""
    path = Path(logs_dir) / TRAJ_NAME
    if not path.is_file():
        return None
    from harbor.models.trajectories import (
        Agent, FinalMetrics, Observation, ObservationResult, Step, ToolCall, Trajectory,
    )
    rows = _lines(path)
    steps: list[Any] = []
    sid = 1
    if instruction:
        steps.append(Step(step_id=sid, source="user", message=instruction))
        sid += 1
    for n, row in enumerate(rows, start=1):
        call_id = f"step-{row.get('step_num', n)}"
        action = row.get("action")
        args = action if isinstance(action, dict) else {"action": _text(action)}
        result = row.get("action_result")
        if result is None and isinstance(row.get("info"), dict) and row["info"]:
            result = row["info"]
        extra = {k: row[k] for k in ("reward", "done", "screenshot_file", "action_timestamp")
                 if row.get(k) is not None}
        steps.append(Step(
            step_id=sid, source="agent", model_name=model_name, message=_text(row.get("response")),
            tool_calls=[ToolCall(tool_call_id=call_id, function_name="computer", arguments=args)],
            observation=(Observation(results=[ObservationResult(source_call_id=call_id,
                                                                content=_text(result))])
                         if result is not None else None),
            extra=extra or None,
        ))
        sid += 1
    final = None
    if usage is not None:
        tc = usage.to_token_counts()
        final = FinalMetrics(total_prompt_tokens=tc["prompt"] or None,
                             total_completion_tokens=tc["completion"] or None,
                             total_cached_tokens=tc["cache_read"] or None,
                             total_steps=len(rows),
                             extra={"cache_write_tokens": tc["cache_write"]} if tc["cache_write"] else None)
    return Trajectory(schema_version="ATIF-v1.7",
                      agent=Agent(name=agent_name or "osworld-overlay", version=agent_version or "unknown",
                                  model_name=model_name),
                      steps=steps, final_metrics=final)


def write_episode_trajectory(folder: str | Path, *, instruction: str, agent_name: str,
                             model_name: str | None = None, usage=None) -> Path | None:
    """``<folder>/agent/trajectory.json`` from the episode's ``traj.jsonl``; None when there is no
    trace or the conversion fails (logged: a trajectory is never worth failing a rollout)."""
    try:
        traj = osworld_traj_to_atif(Path(folder), instruction=instruction, agent_name=agent_name,
                                    agent_version="", model_name=model_name, usage=usage)
        if traj is None:
            return None
        from harbor.utils.trajectory_utils import format_trajectory_json
        out = Path(folder) / "agent" / "trajectory.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_trajectory_json(traj.to_json_dict()), encoding="utf-8")
        return out
    except Exception as exc:  # noqa: BLE001 — best effort
        LOG.warning("ATIF trajectory not written for %s: %s", folder, exc)
        return None


__all__ = ["FORMAT", "osworld_traj_to_atif", "write_episode_trajectory"]
