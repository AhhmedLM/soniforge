"""Cinematic transitions, trailer booms, braams, risers, whooshes, stingers, and drones (10 presets)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.envelopes import apply_fades, exp_decay_envelope
from .primitives import (
    butter_filter,
    colored_noise,
    fm_inharmonic,
    make_stereo_micro_width,
    modal_resonator,
    normalize_peak,
    pitch_drop_body,
    soft_saturate,
)


def synth_sub_boom(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 2.2
    n = max(256, int(round(dur * sr)))
    sub = pitch_drop_body(n, sr, start_hz=115.0, end_hz=28.0, sweep_ms=95, decay_ms=dur * 420.0, harmonic_2=0.35, drive=2.0)
    punch = butter_filter(colored_noise(int(0.08 * sr), "pink", rng), sr, "bandpass", 160, 1400, 3) * exp_decay_envelope(int(0.08 * sr), sr, 1.0, 22.0)
    tail = butter_filter(colored_noise(n, "brown", rng), sr, "lowpass", high_hz=260.0, order=3) * exp_decay_envelope(n, sr, 18.0, dur * 350.0)
    out = make_stereo_micro_width(sub * 0.96 + tail * 0.45, sr, 2.2, 0.14, rng)
    out[: len(punch)] += make_stereo_micro_width(punch * 0.62, sr, 0.4, 0.08, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.4), sr, 1.0, 80.0), -1.0)


def synth_cinematic_braam(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Massive detuned brassy cinematic horn/braam with sub weight, grit, and stereo spread."""
    dur = float(duration) if duration is not None else 2.8
    n = max(256, int(round(dur * sr)))
    root_hz = float(params.get("base_hz", 55.0))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    env = np.power(np.minimum(1.0, t / 0.14), 1.4) * np.exp(-np.maximum(0.0, u - 0.25) * 3.1)
    # Multi-voice detuned brass harmonic stack
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    detunes = (-0.011, -0.004, 0.0, 0.0045, 0.012)
    for idx, dt in enumerate(detunes):
        f = root_hz * (1.0 + dt) * (1.0 - 0.03 * u)
        ph = 2.0 * math.pi * np.cumsum(f) / float(sr)
        # Brassy waveshaped saw-like harmonic blend
        voice = sum((1.0 / h) * np.sin(h * ph + idx * 0.5) for h in range(1, 9))
        w_l = 0.7 if idx % 2 == 0 else 0.35
        w_r = 0.35 if idx % 2 == 0 else 0.7
        left += voice * w_l
        right += voice * w_r
    st = np.stack([left, right], axis=1).astype(np.float32)
    st = soft_saturate(st * 0.65, drive=2.6, asymmetry=0.14)
    st = butter_filter(st, sr, "lowpass", high_hz=2400.0, order=3)
    # Add air rasp & sub foundation
    rasp = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 400.0, 2600.0, 2) * 0.18
    st += make_stereo_micro_width(rasp, sr, 2.5, 0.22, rng)
    st *= env[:, None].astype(np.float32)
    return normalize_peak(apply_fades(st, sr, 12.0, 120.0), -1.0)


def synth_tension_riser(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Accelerating pitch & spectral filter sweep building dramatic anticipation to a crisp cutoff."""
    dur = float(duration) if duration is not None else 3.0
    n = max(256, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    # Accelerating harmonic stack + sweeping filtered noise wash
    f_sweep = 75.0 * np.power(12.0, u ** 1.65)
    ph = 2.0 * math.pi * np.cumsum(f_sweep) / float(sr)
    tonal = (np.sin(ph) + 0.55 * np.sin(1.498 * ph) + 0.35 * np.sin(2.01 * ph)) * np.power(u, 1.5)
    # Time-varying noise swell (3 crossfaded rising bands)
    noise = colored_noise(n, "pink", rng)
    lo = butter_filter(noise, sr, "bandpass", 150, 750, 3) * np.sin(math.pi * np.clip(u * 1.1, 0, 1))
    mid = butter_filter(noise, sr, "bandpass", 650, 2800, 3) * (u ** 1.4)
    hi = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 2200, 9500, 3) * (u ** 2.6)
    # Accelerating pulse shimmer near the climax
    pulse = 0.72 + 0.28 * np.sin(2.0 * math.pi * np.cumsum(3.0 + 18.0 * (u ** 2.0)) / float(sr))
    mono = (tonal.astype(np.float32) * 0.58 + (lo * 0.45 + mid * 0.65 + hi * 0.85)) * pulse.astype(np.float32)
    st = make_stereo_micro_width(mono, sr, 2.2, 0.24, rng)
    return normalize_peak(apply_fades(soft_saturate(st, drive=1.35), sr, 40.0, 14.0), -1.2)


def synth_reverse_suck(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Reversed impact inhale sucking air into a hard cut or hit."""
    dur = float(duration) if duration is not None else 1.1
    n = max(128, int(round(dur * sr)))
    fwd = synth_sub_boom(sr, dur, params, rng)
    cymb = modal_resonator(n, sr, base_hz=float(rng.uniform(480, 680)), material="steel", decay_s=dur * 0.45, brightness=0.88, rng=rng)
    wash = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 400, 6800, 2) * exp_decay_envelope(n, sr, 4.0, dur * 260.0)
    combined = fwd * 0.78 + make_stereo_micro_width(cymb * 0.42 + wash * 0.65, sr, 1.8, 0.20, rng)
    rev = combined[::-1].copy()
    return normalize_peak(apply_fades(rev, sr, 25.0, 6.0), -1.2)


def synth_whoosh_fast(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.45
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / dur
    env = np.maximum(0.0, np.sin(math.pi * u)) ** 2.0
    low = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 90, 480, 2) * env
    mid = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 450, 2800, 3) * (env ** 1.3)
    hi = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 2400, 8200, 2) * (env ** 2.2) * 0.65
    st = make_stereo_micro_width(low * 0.8 + mid * 0.9 + hi, sr, 1.6, 0.20, rng)
    direction = float(params.get("direction", 1.0))  # +1 L->R, -1 R->L
    pan = np.linspace(-0.8 * direction, 0.8 * direction, n, dtype=np.float32)
    st[:, 0] *= np.clip(1.0 - 0.55 * pan, 0.15, 1.35)
    st[:, 1] *= np.clip(1.0 + 0.55 * pan, 0.15, 1.35)
    return normalize_peak(apply_fades(st, sr, 8.0, 18.0), -1.5)


def synth_whoosh_heavy(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.95
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / dur
    env = np.maximum(0.0, np.sin(math.pi * u)) ** 1.6
    sub = pitch_drop_body(n, sr, start_hz=125, end_hz=38, sweep_ms=dur * 380, decay_ms=dur * 480, drive=1.7) * env
    wind = synth_whoosh_fast(sr, dur, params, rng)
    roar = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 55, 360, 3) * env
    out = wind * 0.82 + make_stereo_micro_width(sub * 0.75 + roar * 0.72, sr, 2.4, 0.22, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.35), sr, 14.0, 35.0), -1.2)


def synth_stinger_dark(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Dissonant thriller/horror reveal stinger: sub hit + bowed minor-second metal dissonance."""
    dur = float(duration) if duration is not None else 2.4
    n = max(256, int(round(dur * sr)))
    sub = pitch_drop_body(n, sr, start_hz=92, end_hz=31, sweep_ms=70, decay_ms=dur * 380, drive=1.8)
    m1 = fm_inharmonic(n, sr, carrier_hz=233.0, mod_ratio=1.06, mod_index_start=4.8, mod_index_end=0.6, decay_s=dur * 0.65)
    m2 = fm_inharmonic(n, sr, carrier_hz=247.0, mod_ratio=2.83, mod_index_start=3.6, mod_index_end=0.4, decay_s=dur * 0.58)
    scrape = modal_resonator(n, sr, base_hz=690.0, material="steel", decay_s=dur * 0.5, brightness=0.85, rng=rng)
    out = make_stereo_micro_width(sub * 0.85 + scrape * 0.45, sr, 1.8, 0.16, rng)
    out[:, 0] += m1 * 0.55 + m2 * 0.25
    out[:, 1] += m2 * 0.55 + m1 * 0.25
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.35), sr, 4.0, 120.0), -1.2)


def synth_drone_ominous(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 4.0
    n = max(256, int(round(dur * sr)))
    root = float(params.get("base_hz", 48.0))
    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo1 = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.21 * t)
    lfo2 = 0.75 + 0.25 * np.cos(2.0 * math.pi * 0.34 * t + 0.9)
    left = (
        0.70 * np.sin(2.0 * math.pi * root * t)
        + 0.42 * np.sin(2.0 * math.pi * (root * 1.498) * t + 0.4) * lfo1
        + 0.25 * np.sin(2.0 * math.pi * (root * 2.012) * t) * lfo2
    )
    right = (
        0.70 * np.sin(2.0 * math.pi * (root * 1.003) * t + 0.3)
        + 0.42 * np.sin(2.0 * math.pi * (root * 1.503) * t) * lfo2
        + 0.25 * np.sin(2.0 * math.pi * (root * 1.991) * t + 0.8) * lfo1
    )
    air = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 60.0, 420.0, 3) * 0.38
    st = np.stack([left, right], axis=1).astype(np.float32) * 0.65 + make_stereo_micro_width(air, sr, 4.0, 0.24, rng)
    st = soft_saturate(st, drive=1.45)
    return normalize_peak(apply_fades(st, sr, 180.0, 260.0), -4.5)


def synth_drone_ethereal(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 4.0
    n = max(256, int(round(dur * sr)))
    root = float(params.get("base_hz", 146.83))  # D3 open fifth/ninth pad
    t = np.arange(n, dtype=np.float64) / float(sr)
    ratios = (1.0, 1.5, 2.0, 2.25, 3.0)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for idx, r in enumerate(ratios):
        swell = 0.65 + 0.35 * np.sin(2.0 * math.pi * (0.14 + idx * 0.05) * t + idx * 1.1)
        amp = 0.6 / (1.0 + 0.4 * idx)
        left += amp * swell * np.sin(2.0 * math.pi * (root * r * (1.0 - 0.002)) * t)
        right += amp * swell * np.sin(2.0 * math.pi * (root * r * (1.0 + 0.002)) * t + 0.5)
    shimmer = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 900.0, 4200.0, 3) * 0.14
    st = np.stack([left, right], axis=1).astype(np.float32) + make_stereo_micro_width(shimmer, sr, 3.5, 0.25, rng)
    return normalize_peak(apply_fades(st, sr, 240.0, 320.0), -5.0)


def synth_impact_trailer(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Signature trailer hit: metallic transient + sub boom + wide distorted mid punch."""
    dur = float(duration) if duration is not None else 2.4
    n = max(256, int(round(dur * sr)))
    boom = synth_sub_boom(sr, dur, params, rng)
    metal = modal_resonator(n, sr, base_hz=float(rng.uniform(220, 310)), material="steel", decay_s=0.65, brightness=0.88, rng=rng)
    crack = butter_filter(colored_noise(int(0.06 * sr), "white", rng), sr, "bandpass", 1200, 8200, 3) * exp_decay_envelope(int(0.06 * sr), sr, 0.3, 14.0)
    out = boom * 0.92 + make_stereo_micro_width(metal * 0.58, sr, 1.8, 0.18, rng)
    out[: len(crack)] += make_stereo_micro_width(crack * 0.85, sr, 0.3, 0.12, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.5), sr, 0.4, 90.0), -1.0)


CINEMA_FX_PRESETS: dict[str, tuple[str, Any]] = {
    "sub_boom": ("cinema_fx", synth_sub_boom),
    "cinematic_braam": ("cinema_fx", synth_cinematic_braam),
    "tension_riser": ("cinema_fx", synth_tension_riser),
    "reverse_suck": ("cinema_fx", synth_reverse_suck),
    "whoosh_fast": ("cinema_fx", synth_whoosh_fast),
    "whoosh_heavy": ("cinema_fx", synth_whoosh_heavy),
    "stinger_dark": ("cinema_fx", synth_stinger_dark),
    "drone_ominous": ("cinema_fx", synth_drone_ominous),
    "drone_ethereal": ("cinema_fx", synth_drone_ethereal),
    "impact_trailer": ("cinema_fx", synth_impact_trailer),
}
