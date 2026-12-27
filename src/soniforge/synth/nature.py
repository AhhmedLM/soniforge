"""Physical nature, weather, and elemental SFX synthesis (9 presets)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.envelopes import apply_fades, exp_decay_envelope
from .primitives import (
    butter_filter,
    colored_noise,
    granular_scatter,
    make_stereo_micro_width,
    modal_resonator,
    normalize_peak,
    pitch_drop_body,
    soft_saturate,
)


def synth_thunder_crack(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 3.2
    n = max(256, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Sharp lightning leader snap + undulating deep cloud roll
    snap = butter_filter(colored_noise(int(0.14 * sr), "white", rng), sr, "bandpass", 650, 7200, 3) * exp_decay_envelope(int(0.14 * sr), sr, 0.5, 28.0)
    roll_env = exp_decay_envelope(n, sr, 18.0, dur * 380.0) * (0.65 + 0.35 * np.sin(2.0 * math.pi * 1.9 * t + 0.4) * np.cos(2.0 * math.pi * 0.7 * t))
    low = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 32.0, 210.0, 3) * roll_env
    mid = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 180.0, 1250.0, 2) * exp_decay_envelope(n, sr, 6.0, dur * 190.0)
    sub = pitch_drop_body(int(min(n, 0.65 * sr)), sr, start_hz=110, end_hz=28, sweep_ms=80, decay_ms=260, drive=1.8)
    out = make_stereo_micro_width(low * 0.95 + mid * 0.55, sr, 3.2, 0.25, rng)
    out[: len(snap)] += make_stereo_micro_width(snap * 0.92, sr, 0.4, 0.14, rng)
    out[: len(sub)] += make_stereo_micro_width(sub * 0.72, sr, 0.8, 0.08, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.4), sr, 0.8, 120.0), -1.0)


def synth_thunder_rumble(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 4.0
    n = max(256, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / dur
    env = np.power(np.sin(math.pi * u), 1.3) * (0.65 + 0.35 * np.sin(2.0 * math.pi * 1.3 * t + float(rng.uniform(0, 6))))
    low = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 28.0, 165.0, 3) * env
    mid = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 130.0, 420.0, 2) * env * 0.42
    out = make_stereo_micro_width(low + mid, sr, 4.5, 0.28, rng)
    return normalize_peak(apply_fades(out, sr, 60.0, 180.0), -2.5)


def synth_fire_crackle(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.4
    n = max(128, int(round(dur * sr)))
    pops = granular_scatter(n, sr, grain_count=48, grain_ms=(2, 10), freq_range=(1800, 11000), cluster_decay=0.85, stereo=True, rng=rng)
    bed = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 65.0, 380.0, 2) * 0.42
    hiss = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 1200.0, 5400.0, 2) * 0.22
    out = pops * 0.85 + make_stereo_micro_width(bed + hiss, sr, 1.8, 0.16, rng)
    return normalize_peak(apply_fades(out, sr, 15.0, 40.0), -3.0)


def synth_water_splash(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.05
    n = max(128, int(round(dur * sr)))
    plunge = pitch_drop_body(int(0.18 * sr), sr, start_hz=280, end_hz=72, sweep_ms=35, decay_ms=85, drive=1.25)
    spray = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 550.0, 8200.0, 2) * exp_decay_envelope(n, sr, 8.0, dur * 240.0)
    bubbles = granular_scatter(n, sr, grain_count=58, grain_ms=(6, 26), freq_range=(600, 6200), cluster_decay=1.35, stereo=True, rng=rng)
    out = make_stereo_micro_width(spray * 0.72, sr, 1.8, 0.20, rng) + bubbles * 0.78
    out[: len(plunge)] += make_stereo_micro_width(plunge * 0.65, sr, 0.5, 0.06, rng)
    return normalize_peak(apply_fades(out, sr, 3.0, 45.0), -1.8)


def synth_water_drip(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Physical Minnaert cavity bubble upward pitch chirp + subtle surface ripple."""
    dur = float(duration) if duration is not None else 0.18
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = float(params.get("base_hz", rng.uniform(720.0, 1250.0)))
    # Upward exponential bubble frequency sweep (signature water drip physics)
    freq_t = f0 * (1.0 + 1.35 * (1.0 - np.exp(-t / 0.018)))
    ph = 2.0 * math.pi * np.cumsum(freq_t) / float(sr)
    bubble = np.sin(ph) * np.exp(-t / 0.016)
    splash_micro = butter_filter(colored_noise(int(0.014 * sr), "white", rng), sr, "bandpass", 2200, 7800, 2) * exp_decay_envelope(int(0.014 * sr), sr, 0.4, 3.5)
    mono = bubble.astype(np.float32)
    mono[: len(splash_micro)] += splash_micro * 0.28
    out = make_stereo_micro_width(mono, sr, 0.5, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 0.6, 12.0), -3.0)


def synth_wind_gust(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 2.2
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / dur
    env = np.power(np.sin(math.pi * u), 1.6)
    low = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 95.0, 380.0, 3) * env
    howl = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 420.0, 1150.0, 4) * (env ** 1.4)
    air = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 1500.0, 4200.0, 2) * (env ** 1.8) * 0.28
    st = make_stereo_micro_width(low * 0.85 + howl * 0.72 + air, sr, 3.0, 0.24, rng)
    pan_curve = np.linspace(-0.55, 0.55, n, dtype=np.float32)
    st[:, 0] *= 1.0 - 0.35 * pan_curve
    st[:, 1] *= 1.0 + 0.35 * pan_curve
    return normalize_peak(apply_fades(st, sr, 30.0, 60.0), -2.2)


def synth_rock_tumble(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.5
    n = max(128, int(round(dur * sr)))
    boulders = granular_scatter(n, sr, grain_count=18, grain_ms=(18, 48), freq_range=(180, 1200), cluster_decay=1.2, material="stone", stereo=True, rng=rng)
    pebbles = granular_scatter(n, sr, grain_count=56, grain_ms=(5, 18), freq_range=(900, 6200), cluster_decay=1.1, material="stone", stereo=True, rng=rng)
    rumble = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 45.0, 220.0, 2) * exp_decay_envelope(n, sr, 25.0, dur * 380.0)
    out = boulders * 0.82 + pebbles * 0.65 + make_stereo_micro_width(rumble * 0.45, sr, 1.5, 0.12, rng)
    return normalize_peak(apply_fades(out, sr, 8.0, 45.0), -1.8)


def synth_leaves_rustle(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.1
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.maximum(0.0, np.sin(math.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.1
    crisp = granular_scatter(n, sr, grain_count=64, grain_ms=(6, 22), freq_range=(2000, 9500), cluster_decay=0.95, stereo=True, rng=rng)
    wash = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 1400.0, 6800.0, 2) * 0.45
    out = (crisp * 0.85 + make_stereo_micro_width(wash, sr, 2.0, 0.18, rng)) * env[:, None]
    return normalize_peak(apply_fades(out, sr, 18.0, 45.0), -3.5)


def synth_ice_crack(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.85
    n = max(128, int(round(dur * sr)))
    # Sharp crystalline fracture + ringing glass/ice modal dispersion
    snap = butter_filter(colored_noise(int(0.05 * sr), "white", rng), sr, "bandpass", 1800, 9500, 3) * exp_decay_envelope(int(0.05 * sr), sr, 0.3, 12.0)
    creak = modal_resonator(n, sr, base_hz=float(rng.uniform(420, 620)), material="glass", decay_s=0.28, brightness=0.88, rng=rng)
    shards = granular_scatter(n, sr, grain_count=34, grain_ms=(6, 24), freq_range=(1600, 9200), cluster_decay=2.0, material="glass", stereo=True, rng=rng)
    sub = pitch_drop_body(int(0.22 * sr), sr, start_hz=190, end_hz=45, sweep_ms=34, decay_ms=90, drive=1.35)
    out = make_stereo_micro_width(creak * 0.72, sr, 1.2, 0.14, rng) + shards * 0.78
    out[: len(snap)] += make_stereo_micro_width(snap * 0.85, sr, 0.3, 0.12, rng)
    out[: len(sub)] += make_stereo_micro_width(sub * 0.55, sr, 0.5, 0.06, rng)
    return normalize_peak(apply_fades(out, sr, 0.5, 25.0), -1.5)


NATURE_PRESETS: dict[str, tuple[str, Any]] = {
    "thunder_crack": ("nature", synth_thunder_crack),
    "thunder_rumble": ("nature", synth_thunder_rumble),
    "fire_crackle": ("nature", synth_fire_crackle),
    "water_splash": ("nature", synth_water_splash),
    "water_drip": ("nature", synth_water_drip),
    "wind_gust": ("nature", synth_wind_gust),
    "rock_tumble": ("nature", synth_rock_tumble),
    "leaves_rustle": ("nature", synth_leaves_rustle),
    "ice_crack": ("nature", synth_ice_crack),
}
