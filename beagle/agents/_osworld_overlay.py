"""Shared base of the OSWorld-V2 evolvee overlays (opengcua, vanilla, agent-s3).

Each overlay is a white-box evolvee (``Runnable`` + ``Evolvable``): a repo you own whose
``harness/agent.py`` the OSWorld-V2 tree's runner imports. Rollouts go through the osworld-v2
benchmark's native runner (``beagle.benchmarks.osworld_v2``), never through :meth:`run`.

What the adapter owns (docs/onboarding-an-agent.md §3):

* **Usage** (§3.2): :meth:`episode_usage` reads the overlay's own ``harness_trace.json`` and
  normalises it into :class:`~beagle.agents.core.usage.Usage`. Every overlay calls the Anthropic
  Messages API, so cache read/write are *in addition to* ``input_tokens`` (checked on stored
  episodes: ``input_tokens < cache_read_input_tokens`` occurs, which a subset count cannot do).
  A parse miss returns None (no tokens), never an error.
* **Trajectory** (§3.3): every overlay's episode writes the runner's ``traj.jsonl``; the
  osworld-v2 plugin converts it to ATIF (format ``osworld-traj``) post-job.
* :data:`UNPROVIDED`: what an overlay's native output cannot give (listed in the PR4 ledger).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from beagle.agents.core import Agent, AgentSource, Evolvable, Runnable
from beagle.agents.core.usage import Usage
from beagle.types import TaskResult

TRACE_NAMES = ("harness_trace.json", "logs/harness_trace.json")


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def anthropic_usage(block: dict) -> Usage:
    """One Anthropic-shaped usage dict (``input_tokens``, ``output_tokens``,
    ``cache_read_input_tokens``, ``cache_creation_input_tokens``) as :class:`Usage`."""
    return Usage(input_uncached=_count(block.get("input_tokens")),
                 cache_read=_count(block.get("cache_read_input_tokens")),
                 cache_write=_count(block.get("cache_creation_input_tokens")),
                 output=_count(block.get("output_tokens")))


def read_trace(folder: str | Path) -> dict | None:
    """The episode's ``harness_trace.json`` (top level or under ``logs/``), or None."""
    for name in TRACE_NAMES:
        path = Path(folder) / name
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return payload if isinstance(payload, dict) else None
    return None


class OSWorldOverlayEvolvee(Agent, Runnable, Evolvable):
    """Base of the four overlays. A subclass sets ``name`` (via ``@register``), :attr:`REPO`
    and, if its trace differs, :meth:`usage_from_trace`."""

    #: Placeholder for your experiment copy; a config's ``source.repo`` wins.
    REPO = "https://github.com/<your-org>/<overlay>-evolvee.git"
    ENTRYPOINT = "harness/agent.py"
    TRAJECTORY_FORMAT = "osworld-traj"
    #: Usage buckets or trajectory parts this overlay's native output does not record.
    UNPROVIDED: tuple[str, ...] = ()

    def _default_source(self) -> AgentSource:
        src = self.spec.source
        if src is not None and src.repo:
            if not src.entrypoint:
                return AgentSource(repo=src.repo, ref=src.ref or "root", entrypoint=self.ENTRYPOINT)
            return src
        return AgentSource(repo=self.REPO, ref="root", entrypoint=self.ENTRYPOINT)

    def run(self, task, task_ctx, *, runtime) -> TaskResult:
        raise NotImplementedError(f"{self.name} rollouts go through the osworld-v2 harness")

    @classmethod
    def usage_from_trace(cls, payload: dict) -> Usage | None:
        """Default (vanilla): the ``cost`` block; without one, the sum of the
        ``events[].usage`` dicts."""
        cost = payload.get("cost")
        if isinstance(cost, dict) and any(k in cost for k in ("input_tokens", "output_tokens")):
            return anthropic_usage(cost)
        events = [e.get("usage") for e in payload.get("events") or []
                  if isinstance(e, dict) and isinstance(e.get("usage"), dict)]
        if not events:
            return None
        total = Usage()
        for block in events:
            u = anthropic_usage(block)
            total = Usage(*(a + b for a, b in zip(total, u)))
        return total

    @classmethod
    def episode_usage(cls, folder: str | Path | None) -> Usage | None:
        """The episode's token usage from its ``harness_trace.json``; None on any miss."""
        if folder is None:
            return None
        payload = read_trace(folder)
        if payload is None:
            return None
        try:
            return cls.usage_from_trace(payload)
        except Exception:  # noqa: BLE001 — a parse miss must never fail the run (§3.2)
            return None


__all__ = ["OSWorldOverlayEvolvee", "anthropic_usage", "read_trace"]
