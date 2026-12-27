"""Offline deterministic DSP & Physical Modeling provider (default SoniForge backend)."""

from __future__ import annotations

import numpy as np

from ..core.types import CustomRecipeSpec, SFXEventSpec, ValidationError
from ..synth.composer import synthesize_custom_recipe
from ..synth.registry import synthesize_sfx
from .base import BaseAudioProvider


class DSPProvider(BaseAudioProvider):
    """Synthesizes 64 built-in physical presets or multi-layer YAML custom recipes offline."""

    name = "dsp"

    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        var_idx = int(event.variation) if event.variation is not None else 0
        seed = int(event.seed) if event.seed is not None else 2026

        if event.recipe is not None:
            if event.recipe.layers:
                return synthesize_custom_recipe(event.recipe, sr=sr, variation=var_idx)
            if event.recipe.sfx:
                return synthesize_sfx(
                    event.recipe.sfx,
                    sr=sr,
                    duration=event.duration or event.recipe.duration,
                    params={**event.recipe.params, **event.params},
                    variation=var_idx,
                    seed=seed,
                    pitch_semitones=event.pitch_semitones,
                    pitch_jitter_st=event.pitch_jitter_st or event.recipe.pitch_jitter_st,
                    timbre_jitter=event.timbre_jitter or event.recipe.timbre_jitter,
                    gain_jitter_db=event.gain_jitter_db or event.recipe.gain_jitter_db,
                )

        if event.layers:
            recipe = CustomRecipeSpec(
                name=event.label or f"inline_recipe_{event_index}",
                duration=event.duration,
                sample_rate=sr,
                layers=event.layers,
                seed=seed,
                variation=var_idx,
                pitch_jitter_st=event.pitch_jitter_st,
                timbre_jitter=event.timbre_jitter,
                gain_jitter_db=event.gain_jitter_db,
            )
            return synthesize_custom_recipe(recipe, sr=sr, variation=var_idx)

        if event.sfx:
            return synthesize_sfx(
                event.sfx,
                sr=sr,
                duration=event.duration,
                params=event.params,
                variation=var_idx,
                seed=seed,
                pitch_semitones=event.pitch_semitones,
                pitch_jitter_st=event.pitch_jitter_st,
                timbre_jitter=event.timbre_jitter,
                gain_jitter_db=event.gain_jitter_db,
            )

        raise ValidationError(
            f"DSP event #{event_index} requires one of 'sfx', 'layers', or 'recipe'"
        )
