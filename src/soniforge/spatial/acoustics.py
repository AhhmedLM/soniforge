"""Synthetic physical Room Impulse Responses (10 acoustic spaces) and FFT stereo convolution reverb."""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from ..core.audio_io import assert_finite_audio, ensure_stereo
from ..core.types import RoomConfig, ValidationError
from ..synth.primitives import butter_filter

# 10 curated physical acoustic environments
ROOM_PRESETS: dict[str, dict[str, Any]] = {
    "studio_dry": {
        "rt60_s": 0.08,
        "predelay_ms": 2.0,
        "early_taps_ms": [4.0, 8.5, 13.0],
        "early_gain": 0.15,
        "damping_hz": 6500.0,
        "low_cut_hz": 120.0,
        "tail_gain": 0.10,
    },
    "small_room": {
        "rt60_s": 0.42,
        "predelay_ms": 8.0,
        "early_taps_ms": [9.0, 14.5, 21.0, 29.0, 38.0],
        "early_gain": 0.62,
        "damping_hz": 4800.0,
        "low_cut_hz": 110.0,
        "tail_gain": 0.48,
    },
    "wooden_hall": {
        "rt60_s": 1.15,
        "predelay_ms": 18.0,
        "early_taps_ms": [18.0, 27.0, 39.0, 54.0, 71.0, 92.0],
        "early_gain": 0.65,
        "damping_hz": 3600.0,
        "low_cut_hz": 95.0,
        "tail_gain": 0.68,
    },
    "stone_cathedral": {
        "rt60_s": 2.90,
        "predelay_ms": 34.0,
        "early_taps_ms": [34.0, 52.0, 74.0, 102.0, 135.0, 178.0],
        "early_gain": 0.58,
        "damping_hz": 4200.0,
        "low_cut_hz": 120.0,
        "tail_gain": 0.85,
    },
    "alley_slapback": {
        "rt60_s": 0.78,
        "predelay_ms": 24.0,
        "early_taps_ms": [24.0, 58.0, 96.0, 142.0, 195.0],
        "early_gain": 0.88,
        "damping_hz": 4400.0,
        "low_cut_hz": 160.0,
        "tail_gain": 0.46,
    },
    "canyon_echo": {
        "rt60_s": 2.40,
        "predelay_ms": 85.0,
        "early_taps_ms": [85.0, 175.0, 290.0, 440.0, 620.0],
        "early_gain": 0.92,
        "damping_hz": 2600.0,
        "low_cut_hz": 180.0,
        "tail_gain": 0.62,
    },
    "metal_corridor": {
        "rt60_s": 1.35,
        "predelay_ms": 12.0,
        "early_taps_ms": [12.0, 21.0, 33.0, 47.0, 64.0, 82.0],
        "early_gain": 0.82,
        "damping_hz": 7400.0,
        "low_cut_hz": 150.0,
        "tail_gain": 0.72,
    },
    "open_desert": {
        "rt60_s": 0.52,
        "predelay_ms": 28.0,
        "early_taps_ms": [28.0, 65.0, 118.0],
        "early_gain": 0.36,
        "damping_hz": 2400.0,
        "low_cut_hz": 160.0,
        "tail_gain": 0.28,
    },
    "underwater": {
        "rt60_s": 1.45,
        "predelay_ms": 16.0,
        "early_taps_ms": [16.0, 31.0, 52.0, 79.0],
        "early_gain": 0.55,
        "damping_hz": 680.0,
        "low_cut_hz": 45.0,
        "tail_gain": 0.78,
    },
    "helmet_interior": {
        "rt60_s": 0.16,
        "predelay_ms": 3.0,
        "early_taps_ms": [3.5, 6.2, 9.8, 14.5, 20.0],
        "early_gain": 0.95,
        "damping_hz": 2200.0,
        "low_cut_hz": 220.0,
        "tail_gain": 0.35,
    },
}


def generate_room_ir(room: RoomConfig, sr: int = 48000) -> np.ndarray:
    """Synthesize a stereo (M, 2) physical Room Impulse Response (early reflections + diffused tail)."""
    preset = room.preset.strip().lower()
    if preset not in ROOM_PRESETS:
        raise ValidationError(
            f"Unknown room_preset '{room.preset}'. Available: {sorted(ROOM_PRESETS)}"
        )
    spec = ROOM_PRESETS[preset]
    rt60 = max(0.05, float(spec["rt60_s"]) * float(np.clip(room.decay_scale, 0.25, 2.5)))
    predelay_ms = float(room.predelay_ms if room.predelay_ms is not None else spec["predelay_ms"])
    # Cap IR length cleanly to 3.5 seconds for fast FFT convolution
    ir_dur = min(3.5, max(0.18, rt60 * 1.15 + predelay_ms / 1000.0))
    n = max(128, int(round(ir_dur * sr)))

    h = zlib.crc32(preset.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.RandomState((int(room.seed) + h) & 0x7FFFFFFF)
    ir = np.zeros((n, 2), dtype=np.float32)

    # 1. Early reflections geometry (alternating subtle L/R stereo taps with distance decay)
    e_gain = float(spec["early_gain"])
    for idx, tap_ms in enumerate(spec["early_taps_ms"]):
        t_ms = tap_ms * (0.85 + 0.15 * room.decay_scale)
        s_l = int(round((t_ms + rng.uniform(-0.8, 0.8)) * sr / 1000.0))
        s_r = int(round((t_ms + rng.uniform(-0.8, 0.8)) * sr / 1000.0))
        amp = e_gain * (0.76 ** idx)
        sign_l = 1.0 if idx % 2 == 0 else -1.0
        sign_r = -sign_l if idx % 3 == 1 else sign_l
        if 0 <= s_l < n:
            ir[s_l, 0] += amp * sign_l * (0.95 if idx % 2 == 0 else 0.72)
        if 0 <= s_r < n:
            ir[s_r, 1] += amp * sign_r * (0.72 if idx % 2 == 0 else 0.95)

    # 2. Diffused exponentially decaying late tail (frequency-damped stereo noise)
    pd_s = min(n - 16, max(1, int(round(predelay_ms * sr / 1000.0))))
    tail_len = n - pd_s
    t = np.arange(tail_len, dtype=np.float32) / float(sr)
    # RT60 => -60 dB decay (e^-6.907755)
    tau = max(0.015, rt60 / 6.907755)
    env_main = np.exp(-t / tau)
    env_hi = np.exp(-t / max(0.01, tau * (0.65 - 0.35 * float(np.clip(room.damping, 0.0, 1.0)))))

    # Common + decorrelated stereo diffusion keeps stereo correlation healthy (> 0.2)
    c_noise = rng.randn(tail_len).astype(np.float32)
    l_noise = 0.65 * c_noise + 0.55 * rng.randn(tail_len).astype(np.float32)
    r_noise = 0.65 * c_noise + 0.55 * rng.randn(tail_len).astype(np.float32)
    tail_raw = np.stack([l_noise, r_noise], axis=1)

    damp_hz = float(spec["damping_hz"]) * (1.25 - 0.55 * float(np.clip(room.damping, 0.0, 1.0)))
    lo_tail = butter_filter(tail_raw, sr, "lowpass", high_hz=max(250.0, damp_hz * 0.55), order=2) * env_main[:, None]
    hi_tail = butter_filter(tail_raw, sr, "bandpass", low_hz=max(260.0, damp_hz * 0.5), high_hz=max(500.0, damp_hz * 1.4), order=2) * env_hi[:, None]
    tail = (lo_tail * 0.75 + hi_tail * 0.45) * float(spec["tail_gain"])
    # Smooth onset ramp for tail
    onset = min(tail_len // 4, max(8, int(0.012 * sr)))
    tail[:onset] *= np.linspace(0.0, 1.0, onset, dtype=np.float32)[:, None]

    ir[pd_s:] += tail
    # Clean low-cut to prevent sub-bass mud buildup in reverb tail
    ir = butter_filter(ir, sr, "highpass", low_hz=float(spec["low_cut_hz"]), order=2)

    # Energy-normalize IR so wet_mix stays consistent across small rooms and cathedrals
    rms_energy = float(np.sqrt(np.sum(ir * ir) / 2.0))
    if rms_energy > 1e-6:
        ir = ir / rms_energy

    # Width control
    w = float(np.clip(room.stereo_width, 0.0, 1.25))
    mid = 0.5 * (ir[:, 0] + ir[:, 1])
    side = 0.5 * (ir[:, 0] - ir[:, 1]) * w
    ir = np.stack([mid + side, mid - side], axis=1).astype(np.float32)
    assert_finite_audio(ir, context=f"room IR '{preset}'")
    return ir


def apply_room_reverb(
    samples: np.ndarray,
    room: RoomConfig,
    sr: int = 48000,
    wet_mix: float | None = None,
    keep_length: bool = True,
) -> np.ndarray:
    """Convolve stereo (or mono) audio with a physical Room Impulse Response using FFT convolution."""
    wet = float(np.clip(room.wet_mix if wet_mix is None else wet_mix, 0.0, 1.0))
    st = ensure_stereo(samples)
    if wet <= 1e-4 or room.preset.strip().lower() == "studio_dry" and wet_mix is None:
        return st.copy()

    ir = generate_room_ir(room, sr=sr)
    conv_l = fftconvolve(st[:, 0], ir[:, 0], mode="full").astype(np.float32)
    conv_r = fftconvolve(st[:, 1], ir[:, 1], mode="full").astype(np.float32)
    wet_sig = np.stack([conv_l, conv_r], axis=1)

    if keep_length:
        wet_sig = wet_sig[: st.shape[0]]
        dry_sig = st
    else:
        dry_sig = np.zeros_like(wet_sig)
        dry_sig[: st.shape[0]] = st

    dry_gain = float(np.cos(0.5 * np.pi * wet * 0.65))
    out = dry_sig * dry_gain + wet_sig * wet
    assert_finite_audio(out, context=f"room reverb '{room.preset}'")
    return out.astype(np.float32)
