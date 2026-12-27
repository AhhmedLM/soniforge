"""Sci-Fi, Magic, Energy, and Tactile UI SFX synthesis (8 presets — rich multi-layer DSP, zero raw beeps)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.envelopes import apply_fades, exp_decay_envelope
from .primitives import (
    butter_filter,
    colored_noise,
    fm_inharmonic,
    granular_scatter,
    make_stereo_micro_width,
    modal_resonator,
    normalize_peak,
    pitch_drop_body,
    soft_saturate,
)


def synth_laser_blast(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.48
    n = max(64, int(round(dur * sr)))
    zap = pitch_drop_body(n, sr, start_hz=2600.0, end_hz=110.0, sweep_ms=34, decay_ms=145, harmonic_2=0.45, drive=2.2)
    fm_ring = fm_inharmonic(n, sr, carrier_hz=1450.0, mod_ratio=1.87, mod_index_start=6.0, mod_index_end=0.3, decay_s=0.14, pitch_bend_ratio=0.22)
    plasma = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 1800, 9600, 3) * exp_decay_envelope(n, sr, 0.5, 58.0)
    sub = pitch_drop_body(int(0.16 * sr), sr, start_hz=140, end_hz=38, sweep_ms=26, decay_ms=65, drive=1.5)
    out = make_stereo_micro_width(zap * 0.85 + fm_ring * 0.58 + plasma * 0.48, sr, 1.0, 0.14, rng)
    out[: len(sub)] += make_stereo_micro_width(sub * 0.55, sr, 0.4, 0.05, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.35), sr, 0.4, 18.0), -1.2)


def synth_energy_charge(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.8
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    f_t = 95.0 * np.power(11.0, u ** 1.45)
    ph = 2.0 * math.pi * np.cumsum(f_t) / float(sr)
    mod = np.sin(2.0 * math.pi * np.cumsum(f_t * 2.13) / float(sr))
    core = np.sin(ph + (1.2 + 3.5 * u) * mod) * np.power(u, 1.2)
    crackle = granular_scatter(n, sr, grain_count=42, grain_ms=(4, 16), freq_range=(2200, 9800), cluster_decay=0.55, stereo=True, rng=rng) * (u[:, None] ** 1.3)
    out = make_stereo_micro_width(core.astype(np.float32) * 0.78, sr, 1.4, 0.18, rng) + crackle * 0.45
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 24.0, 12.0), -1.5)


def synth_portal_hum(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 3.2
    n = max(256, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo = 1.0 + 0.18 * np.sin(2.0 * math.pi * 0.65 * t)
    sub = np.sin(2.0 * math.pi * 62.0 * t) * 0.65 + np.sin(2.0 * math.pi * 93.1 * t) * 0.40
    shimmer = np.sin(2.0 * math.pi * 248.0 * t + 1.8 * np.sin(2.0 * math.pi * 372.5 * t)) * 0.32 * lfo
    wind = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 320.0, 2400.0, 3) * (0.45 + 0.25 * np.sin(2.0 * math.pi * 0.45 * t))
    out = make_stereo_micro_width((sub + shimmer).astype(np.float32) + wind * 0.42, sr, 3.0, 0.24, rng)
    return normalize_peak(apply_fades(out, sr, 120.0, 180.0), -3.0)


def synth_sci_fi_door(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Pneumatic air hiss + servo whine + sealed bulkhead lock click."""
    dur = float(duration) if duration is not None else 1.15
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    hiss_n = min(n, int(0.32 * sr))
    hiss = butter_filter(colored_noise(hiss_n, "white", rng), sr, "bandpass", 2200, 10500, 3) * exp_decay_envelope(hiss_n, sr, 4.0, 95.0)
    servo_f = 180.0 + 260.0 * np.sin(math.pi * u)
    s_win = np.maximum(0.0, np.sin(math.pi * u))
    servo = (np.sin(2.0 * math.pi * np.cumsum(servo_f) / float(sr)) + 0.35 * np.sin(4.0 * math.pi * np.cumsum(servo_f) / float(sr))) * (s_win ** 1.1)
    slide = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 240, 1800, 3) * (s_win ** 0.8)
    lock = modal_resonator(min(n, int(0.14 * sr)), sr, base_hz=540.0, material="steel", decay_s=0.045, brightness=0.82, rng=rng)
    out = make_stereo_micro_width(servo.astype(np.float32) * 0.42 + slide * 0.62, sr, 1.2, 0.14, rng)
    out[: len(hiss)] += make_stereo_micro_width(hiss * 0.78, sr, 0.8, 0.16, rng)
    off = max(0, n - len(lock) - int(0.02 * sr))
    out[off : off + len(lock)] += make_stereo_micro_width(lock * 0.85, sr, 0.5, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 4.0, 24.0), -2.0)


def synth_ui_confirm(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Tactile glass/wood resonant two-step confirmation chime (never a raw sine beep)."""
    dur = float(duration) if duration is not None else 0.32
    n = max(64, int(round(dur * sr)))
    out = np.zeros((n, 2), dtype=np.float32)
    m1 = modal_resonator(int(0.16 * sr), sr, base_hz=587.33, material="glass", decay_s=0.065, brightness=0.58, rng=rng)
    m2 = modal_resonator(int(0.22 * sr), sr, base_hz=880.0, material="glass", decay_s=0.11, brightness=0.62, rng=rng)
    click = butter_filter(colored_noise(int(0.012 * sr), "white", rng), sr, "bandpass", 2400, 6800, 2) * exp_decay_envelope(int(0.012 * sr), sr, 0.2, 3.0)
    out[: len(m1)] += make_stereo_micro_width(m1 * 0.72, sr, 0.5, 0.06, rng)
    out[: len(click)] += make_stereo_micro_width(click * 0.32, sr, 0.2, 0.06, rng)
    off = min(n - 1, int(0.072 * sr))
    end = min(n, off + len(m2))
    out[off:end] += make_stereo_micro_width(m2[: end - off] * 0.90, sr, 0.7, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 1.0, 14.0), -3.5)


def synth_ui_alert(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Tactile metallic/ceramic two-pulse caution alert with soft harmonic body."""
    dur = float(duration) if duration is not None else 0.42
    n = max(64, int(round(dur * sr)))
    out = np.zeros((n, 2), dtype=np.float32)
    p1 = modal_resonator(int(0.16 * sr), sr, base_hz=660.0, material="ceramic", decay_s=0.06, brightness=0.72, rng=rng)
    p2 = modal_resonator(int(0.20 * sr), sr, base_hz=493.88, material="ceramic", decay_s=0.09, brightness=0.68, rng=rng)
    thump = pitch_drop_body(int(0.07 * sr), sr, start_hz=210, end_hz=88, sweep_ms=16, decay_ms=28, drive=1.2)
    out[: len(p1)] += make_stereo_micro_width(p1 * 0.80, sr, 0.6, 0.08, rng)
    out[: len(thump)] += make_stereo_micro_width(thump * 0.35, sr, 0.3, 0.04, rng)
    off = min(n - 1, int(0.14 * sr))
    end = min(n, off + len(p2))
    out[off:end] += make_stereo_micro_width(p2[: end - off] * 0.88, sr, 0.7, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 1.0, 14.0), -3.0)


def synth_magic_shimmer(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.65
    n = max(128, int(round(dur * sr)))
    sparkles = granular_scatter(n, sr, grain_count=54, grain_ms=(25, 95), freq_range=(1100, 7200), cluster_decay=0.95, material="glass", stereo=True, rng=rng)
    air = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 1200, 6400, 3) * exp_decay_envelope(n, sr, 80.0, dur * 320.0)
    pad = fm_inharmonic(n, sr, carrier_hz=523.25, mod_ratio=1.5, mod_index_start=1.6, mod_index_end=0.1, decay_s=dur * 0.55)
    out = sparkles * 0.85 + make_stereo_micro_width(air * 0.38 + pad * 0.42, sr, 2.2, 0.22, rng)
    return normalize_peak(apply_fades(out, sr, 20.0, 90.0), -2.5)


def synth_electric_arc(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.75
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 120Hz AC mains buzz harmonics modulated by stochastic plasma crackles
    buzz = (
        np.sin(2.0 * math.pi * 120.0 * t)
        + 0.65 * np.sin(2.0 * math.pi * 240.0 * t + 0.5)
        + 0.42 * np.sin(2.0 * math.pi * 360.0 * t + 1.1)
    )
    zaps = granular_scatter(n, sr, grain_count=48, grain_ms=(3, 14), freq_range=(1800, 12000), cluster_decay=1.1, stereo=True, rng=rng)
    gate = (0.35 + 0.65 * np.clip(np.abs(zaps.mean(axis=1)) * 4.5, 0.0, 1.0)).astype(np.float32)
    env = exp_decay_envelope(n, sr, 3.0, dur * 340.0)
    out = zaps * 0.90 + make_stereo_micro_width(soft_saturate(buzz * gate * env, drive=2.2) * 0.52, sr, 0.8, 0.14, rng)
    return normalize_peak(apply_fades(out, sr, 1.5, 22.0), -1.5)


SCIFI_UI_PRESETS: dict[str, tuple[str, Any]] = {
    "laser_blast": ("scifi_ui", synth_laser_blast),
    "energy_charge": ("scifi_ui", synth_energy_charge),
    "portal_hum": ("scifi_ui", synth_portal_hum),
    "sci_fi_door": ("scifi_ui", synth_sci_fi_door),
    "ui_confirm": ("scifi_ui", synth_ui_confirm),
    "ui_alert": ("scifi_ui", synth_ui_alert),
    "magic_shimmer": ("scifi_ui", synth_magic_shimmer),
    "electric_arc": ("scifi_ui", synth_electric_arc),
}
