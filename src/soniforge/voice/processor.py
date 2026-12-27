"""Cinematic Dialogue & Voice Post-Processing (8 FX chains: clean, warm, radio, phone, megaphone, helmet, intercom, ghost)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, ensure_stereo
from ..core.types import RoomConfig, ValidationError
from ..spatial.acoustics import apply_room_reverb
from ..synth.primitives import (
    biquad_peaking,
    biquad_shelf,
    butter_filter,
    colored_noise,
    soft_saturate,
)

VOICE_FX_PRESETS: tuple[str, ...] = (
    "voice_clean",
    "voice_cinematic_warm",
    "voice_radio",
    "voice_phone",
    "voice_megaphone",
    "voice_helmet",
    "voice_intercom",
    "voice_ghost",
)


def _soft_deess(sig: np.ndarray, sr: int, threshold: float = 0.14, strength: float = 0.45) -> np.ndarray:
    """Lightweight split-band sibilance controller targeting 5.5kHz-9.5kHz harshness."""
    if sig.shape[0] < 64 or sr < 22050:
        return sig
    sib = butter_filter(sig, sr, "bandpass", 5500.0, min(9500.0, sr * 0.44), order=2)
    env = np.max(np.abs(sib), axis=1) if sib.ndim == 2 else np.abs(sib)
    win = max(8, int(0.006 * sr))
    env_s = np.convolve(env, np.ones(win, dtype=np.float32) / win, mode="same")
    excess = np.maximum(0.0, env_s - threshold)
    att = np.clip(excess * 4.0 * strength, 0.0, 0.55).astype(np.float32)
    return (sig - sib * (att[:, None] if sig.ndim == 2 else att)).astype(np.float32)


def process_voice(
    samples: np.ndarray,
    sr: int = 48000,
    preset: str | dict[str, Any] = "voice_clean",
    seed: int = 2026,
) -> np.ndarray:
    """
    Apply a studio dialogue/voice FX chain to mono or stereo float32 audio.
    Returns processed stereo (N, 2) float32 audio.
    """
    if isinstance(preset, dict):
        name = str(preset.get("preset", "voice_clean")).strip().lower()
        overrides = preset
    else:
        name = str(preset or "voice_clean").strip().lower()
        overrides = {}

    if name not in VOICE_FX_PRESETS:
        raise ValidationError(
            f"Unknown voice_fx preset '{name}'. Available: {list(VOICE_FX_PRESETS)}"
        )

    st = ensure_stereo(samples)
    if st.shape[0] < 16:
        return st

    rng = np.random.RandomState(seed)

    if name == "voice_clean":
        out = butter_filter(st, sr, "highpass", low_hz=80.0, order=2)
        out = biquad_peaking(out, sr, freq_hz=280.0, q=1.2, gain_db=-1.5)  # trim low-mid boxiness
        out = biquad_peaking(out, sr, freq_hz=3100.0, q=1.1, gain_db=2.2)  # intelligibility presence
        out = _soft_deess(out, sr, threshold=0.14, strength=0.45)

    elif name == "voice_cinematic_warm":
        out = butter_filter(st, sr, "highpass", low_hz=72.0, order=2)
        out = biquad_shelf(out, sr, freq_hz=175.0, gain_db=2.4, kind="low_shelf")
        out = biquad_peaking(out, sr, freq_hz=320.0, q=1.3, gain_db=-2.0)
        out = biquad_peaking(out, sr, freq_hz=2800.0, q=1.1, gain_db=1.8)
        out = biquad_shelf(out, sr, freq_hz=8500.0, gain_db=1.2, kind="high_shelf")
        out = _soft_deess(out, sr, threshold=0.13, strength=0.50)
        out = soft_saturate(out, drive=1.18)

    elif name == "voice_radio":
        out = butter_filter(st, sr, "bandpass", low_hz=380.0, high_hz=3200.0, order=3)
        out = biquad_peaking(out, sr, freq_hz=1650.0, q=1.8, gain_db=4.5)
        out = soft_saturate(out, drive=2.4, asymmetry=0.10)
        static = butter_filter(colored_noise(st.shape[0], "white", rng), sr, "bandpass", 600.0, 3400.0, 2) * 0.032
        out[:, 0] += static
        out[:, 1] += static * 0.9

    elif name == "voice_phone":
        out = butter_filter(st, sr, "bandpass", low_hz=320.0, high_hz=3300.0, order=4)
        out = biquad_peaking(out, sr, freq_hz=1100.0, q=1.4, gain_db=3.0)
        out = soft_saturate(out, drive=1.65)
        hiss = butter_filter(colored_noise(st.shape[0], "pink", rng), sr, "bandpass", 500.0, 3000.0, 2) * 0.015
        out += hiss[:, None]

    elif name == "voice_megaphone":
        out = butter_filter(st, sr, "bandpass", low_hz=450.0, high_hz=3800.0, order=3)
        out = biquad_peaking(out, sr, freq_hz=1250.0, q=2.4, gain_db=6.5)
        out = biquad_peaking(out, sr, freq_hz=2450.0, q=2.2, gain_db=4.5)
        out = soft_saturate(out, drive=3.2, asymmetry=0.14)
        out = apply_room_reverb(out, RoomConfig(preset="alley_slapback", wet_mix=0.22), sr=sr)

    elif name == "voice_helmet":
        out = butter_filter(st, sr, "bandpass", low_hz=180.0, high_hz=3900.0, order=2)
        out = biquad_peaking(out, sr, freq_hz=680.0, q=2.6, gain_db=4.5)
        out = biquad_peaking(out, sr, freq_hz=1450.0, q=2.4, gain_db=-3.5)
        out = soft_saturate(out, drive=1.55)
        out = apply_room_reverb(out, RoomConfig(preset="helmet_interior", wet_mix=0.38), sr=sr)

    elif name == "voice_intercom":
        out = butter_filter(st, sr, "bandpass", low_hz=340.0, high_hz=3600.0, order=3)
        out = biquad_peaking(out, sr, freq_hz=1850.0, q=1.8, gain_db=4.0)
        out = soft_saturate(out, drive=2.0)
        out = apply_room_reverb(out, RoomConfig(preset="metal_corridor", wet_mix=0.26), sr=sr)
        hum = np.sin(2.0 * np.pi * 60.0 * np.arange(st.shape[0], dtype=np.float32) / float(sr)) * 0.012
        out += hum[:, None]

    else:  # voice_ghost
        clean = butter_filter(st, sr, "highpass", low_hz=160.0, order=2)
        rev = apply_room_reverb(clean[::-1].copy(), RoomConfig(preset="stone_cathedral", wet_mix=0.72), sr=sr)[::-1].copy()
        wet = apply_room_reverb(clean, RoomConfig(preset="stone_cathedral", wet_mix=0.55), sr=sr)
        out = clean * 0.62 + rev * 0.38 + wet * 0.48
        out = biquad_shelf(out, sr, freq_hz=5500.0, gain_db=2.5, kind="high_shelf")

    if "drive" in overrides:
        out = soft_saturate(out, drive=float(overrides["drive"]))

    assert_finite_audio(out, context=f"voice_fx '{name}'")
    return out.astype(np.float32)
