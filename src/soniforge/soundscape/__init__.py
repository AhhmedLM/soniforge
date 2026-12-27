"""Multi-layer stereo soundscape synthesis (12 environments)."""

from .generator import SOUNDSCAPE_PRESETS, generate_soundscape_spans, synthesize_soundscape

__all__ = [
    "SOUNDSCAPE_PRESETS",
    "generate_soundscape_spans",
    "synthesize_soundscape",
]
