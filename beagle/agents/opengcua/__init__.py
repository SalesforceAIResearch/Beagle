"""OpenGCUA evolvee: an OSWorld-V2 overlay (shape A), scored by the osworld-v2 benchmark.

Usage: no ``cost`` block; each ``harness_trace.json`` event carries its own Anthropic-shaped
counts (``input_tokens``, ``output_tokens``, ``cache_read_input_tokens``,
``cache_creation_input_tokens``), summed here.
"""

from __future__ import annotations

from beagle.agents._osworld_overlay import OSWorldOverlayEvolvee, anthropic_usage
from beagle.agents.core import register
from beagle.agents.core.usage import Usage


@register("opengcua")
class OpenGCUAEvolvee(OSWorldOverlayEvolvee):
    """White-box evolvee whose source is the opengcua overlay repo."""

    REPO = "https://github.com/<your-org>/opengcua-evolvee.git"  # your experiment copy; a config's source.repo wins

    @classmethod
    def usage_from_trace(cls, payload: dict) -> Usage | None:
        events = [e for e in payload.get("events") or [] if isinstance(e, dict)
                  and any(k in e for k in ("input_tokens", "output_tokens"))]
        if not events:
            return super().usage_from_trace(payload)
        total = Usage()
        for event in events:
            u = anthropic_usage(event)
            total = Usage(*(a + b for a, b in zip(total, u)))
        return total


__all__ = ["OpenGCUAEvolvee"]
