"""Agent-S3 evolvee: an OSWorld-V2 overlay of Agent-S3, scored by the osworld-v2 benchmark.

Usage: ``harness_trace.json`` holds run totals ``tokens.input`` / ``tokens.output`` and a
top-level ``cache_read`` (Anthropic shape: in addition to input). The overlay does not record
cache-creation tokens, so ``cache_write`` is always 0 (:data:`UNPROVIDED`).
"""

from __future__ import annotations

from beagle.agents._osworld_overlay import OSWorldOverlayEvolvee, _count
from beagle.agents.core import register
from beagle.agents.core.usage import Usage


@register("agent-s3")
class AgentS3Agent(OSWorldOverlayEvolvee):
    """White-box evolvee whose source is the agent-s3 overlay repo."""

    REPO = "https://github.com/<your-org>/agent-s3-evolvee.git"  # your experiment copy; a config's source.repo wins
    UNPROVIDED = ("cache_write (the overlay records no cache-creation tokens)",
                  "per-step token counts (run totals only)")

    @classmethod
    def usage_from_trace(cls, payload: dict) -> Usage | None:
        tokens = payload.get("tokens")
        if not isinstance(tokens, dict):
            return super().usage_from_trace(payload)
        return Usage(input_uncached=_count(tokens.get("input")), cache_read=_count(payload.get("cache_read")),
                     cache_write=0, output=_count(tokens.get("output")))


__all__ = ["AgentS3Agent"]
