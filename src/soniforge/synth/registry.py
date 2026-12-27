"""Unified 64-preset physical SFX registry with deterministic round-robin variation."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, db_to_linear
from ..core.types import ValidationError
from .cinema_fx import CINEMA_FX_PRESETS
from .combat import COMBAT_PRESETS
from .foley import FOLEY_PRESETS
from .mechanics import MECHANICS_PRESETS
from .nature import NATURE_PRESETS
from .primitives import pitch_shift_clip
from .scifi_ui import SCIFI_UI_PRESETS

SynthFn = Callable[[int, float | None, dict[str, Any], np.random.RandomState], np.ndarray]

SFX_PRESETS: dict[str, tuple[str, SynthFn]] = {}
for _table in (
    FOLEY_PRESETS,
    MECHANICS_PRESETS,
    COMBAT_PRESETS,
    NATURE_PRESETS,
    CINEMA_FX_PRESETS,
    SCIFI_UI_PRESETS,
):
    SFX_PRESETS.update(_table)

SFX_CATEGORIES: dict[str, list[str]] = {}
for _name, (_cat, _) in sorted(SFX_PRESETS.items()):
    SFX_CATEGORIES.setdefault(_cat, []).append(_name)


def list_sfx_presets(category: str | None = None) -> list[str]:
    """Return sorted list of all built-in physical SFX presets (optionally filtered by category)."""
    if category is None or category == "all":
        return sorted(SFX_PRESETS)
    c = category.strip().lower()
    if c not in SFX_CATEGORIES:
        raise ValidationError(f"Unknown SFX category '{category}'. Available: {sorted(SFX_CATEGORIES)}")
    return list(SFX_CATEGORIES[c])


def get_sfx_info(preset: str) -> dict[str, Any]:
    """Return category and default metadata for a named SFX preset."""
    key = preset.strip().lower()
    if key not in SFX_PRESETS:
        raise ValidationError(f"Unknown SFX preset '{preset}'. Run `soniforge presets` to see all {len(SFX_PRESETS)} presets.")
    cat, _ = SFX_PRESETS[key]
    return {"preset": key, "category": cat}


def synthesize_sfx(
    preset: str,
    sr: int = 48000,
    duration: float | None = None,
    params: dict[str, Any] | None = None,
    variation: int = 0,
    seed: int = 2026,
    pitch_semitones: float = 0.0,
    pitch_jitter_st: float = 0.0,
    timbre_jitter: float = 0.0,
    gain_jitter_db: float = 0.0,
) -> np.ndarray:
    """
    Synthesize a named physical SFX preset into a stereo (N, 2) float32 array in [-1, 1].
    Supports deterministic round-robin `variation` indexing plus pitch, timbre, and gain jitter.
    """
    key = preset.strip().lower()
    if key not in SFX_PRESETS:
        raise ValidationError(
            f"Unknown SFX preset '{preset}'. Available categories: {sorted(SFX_CATEGORIES)} ({len(SFX_PRESETS)} presets)."
        )
    _, fn = SFX_PRESETS[key]
    p = dict(params or {})

    # Deterministic per-preset + per-variation RNG seed (guarantees zero machine-gun duplicates across variations!)
    base_hash = zlib.crc32(key.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.RandomState((int(seed) + base_hash + int(variation) * 7919) & 0x7FFFFFFF)

    if timbre_jitter > 0.0 or variation > 0:
        tj = float(timbre_jitter) if timbre_jitter > 0.0 else 0.06
        b0 = float(p.get("brightness", 0.55))
        p["brightness"] = float(np.clip(b0 + float(rng.uniform(-tj, tj)), 0.08, 1.0))

    sig = fn(int(sr), duration, p, rng)

    total_pitch_st = float(pitch_semitones)
    if pitch_jitter_st > 0.0:
        total_pitch_st += float(rng.uniform(-float(pitch_jitter_st), float(pitch_jitter_st)))
    elif variation > 0:
        # Organic subtle round-robin micro-pitch variance when variation > 0
        total_pitch_st += float(rng.uniform(-0.45, 0.45))
    if abs(total_pitch_st) > 1e-3:
        sig = pitch_shift_clip(sig, total_pitch_st)

    if gain_jitter_db > 0.0:
        sig = sig * db_to_linear(float(rng.uniform(-float(gain_jitter_db), float(gain_jitter_db))))

    assert_finite_audio(sig, context=f"synthesized SFX '{key}'")
    return sig.astype(np.float32)
