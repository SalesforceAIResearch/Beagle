"""Vanilla evolvee: the upstream OSWorld agent as an OSWorld-V2 overlay (shape A), scored by
the osworld-v2 benchmark. Usage: the ``harness_trace.json`` ``cost`` block (Anthropic shape)."""

from __future__ import annotations

from beagle.agents._osworld_overlay import OSWorldOverlayEvolvee
from beagle.agents.core import register


@register("vanilla")
class VanillaAgent(OSWorldOverlayEvolvee):
    """White-box evolvee whose source is the vanilla overlay repo."""

    REPO = "https://github.com/<your-org>/vanilla-evolvee.git"  # your experiment copy; a config's source.repo wins


__all__ = ["VanillaAgent"]
