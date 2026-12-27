"""Physical modeling and multi-layer DSP synthesis engine for SoniForge."""

from .composer import synthesize_custom_recipe
from .registry import (
    SFX_CATEGORIES,
    SFX_PRESETS,
    get_sfx_info,
    list_sfx_presets,
    synthesize_sfx,
)

__all__ = [
    "SFX_CATEGORIES",
    "SFX_PRESETS",
    "get_sfx_info",
    "list_sfx_presets",
    "synthesize_custom_recipe",
    "synthesize_sfx",
]
