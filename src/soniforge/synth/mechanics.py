"""Physical architecture, door, and mechanical SFX synthesis (10 presets)."""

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
    karplus_strong,
    make_stereo_micro_width,
    modal_resonator,
    normalize_peak,
    pitch_drop_body,
    soft_saturate,
)


def synth_door_wood_creak(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Stick-slip hinge friction exciting hollow wooden door modal resonance."""
    dur = float(duration) if duration is not None else 1.25
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    # Non-uniform stick-slip pulse train (starts slow, accelerates mid-swing, stalls near end)
    base_rate = float(params.get("base_hz", rng.uniform(55.0, 95.0)))
    rate_curve = base_rate * (0.55 + 1.15 * np.sin(math.pi * u) ** 1.2 + 0.18 * np.sin(7.0 * math.pi * u))
    phase = 2.0 * math.pi * np.cumsum(rate_curve) / float(sr)
    # Sharp stick-slip impulses
    slip = np.power(0.5 * (1.0 + np.sin(phase)), 6.0)
    wood_exc = (slip - np.mean(slip)) * (0.65 + 0.35 * colored_noise(n, "pink", rng))
    # Pass stick-slip pulses through wooden body & metallic hinge formant bands
    hinge_ring = butter_filter(wood_exc.astype(np.float32), sr, "bandpass", 620.0, 1850.0, 3)
    door_body = butter_filter(wood_exc.astype(np.float32), sr, "bandpass", 180.0, 520.0, 3)
    squeal = butter_filter(wood_exc.astype(np.float32), sr, "bandpass", 2100.0, 3900.0, 3) * 0.42
    env = np.sin(math.pi * u) ** 0.85
    mono = (hinge_ring * 0.85 + door_body * 0.72 + squeal) * env.astype(np.float32)
    return normalize_peak(apply_fades(make_stereo_micro_width(mono, sr, 1.3, 0.15, rng), sr, 12.0, 35.0), -2.5)


def synth_door_wood_slam(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Heavy 4-layer wooden door slam (latch click + frame thump + hollow wood rattle + sub pressure wave)."""
    dur = float(duration) if duration is not None else 0.72
    n = max(128, int(round(dur * sr)))
    intensity = float(np.clip(params.get("intensity", 1.0), 0.3, 1.5))
    sub = pitch_drop_body(n, sr, start_hz=145.0, end_hz=36.0, sweep_ms=34, decay_ms=170, harmonic_2=0.35, drive=1.8)
    wood = modal_resonator(n, sr, base_hz=float(rng.uniform(115, 145)), material="hollow_wood", decay_s=0.22, brightness=0.58, rng=rng)
    crack = butter_filter(colored_noise(int(0.05 * sr), "white", rng), sr, "bandpass", 900.0, 5200.0, 3) * exp_decay_envelope(int(0.05 * sr), sr, 0.5, 14.0)
    rattle = granular_scatter(int(0.24 * sr), sr, grain_count=16, grain_ms=(6, 20), freq_range=(380, 2600), cluster_decay=2.5, material="wood", stereo=True, rng=rng)
    out = np.zeros((n, 2), dtype=np.float32)
    out += make_stereo_micro_width(sub * 0.90, sr, 0.5, 0.05, rng)
    out += make_stereo_micro_width(wood * 0.85, sr, 1.1, 0.12, rng)
    out[: len(crack)] += make_stereo_micro_width(crack * 0.72, sr, 0.3, 0.08, rng)
    off = min(n - 1, int(0.032 * sr))
    end = min(n, off + len(rattle))
    out[off:end] += rattle[: end - off] * 0.42
    return normalize_peak(apply_fades(soft_saturate(out * intensity, drive=1.4), sr, 1.0, 22.0), -1.2)


def synth_door_metal_clang(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.15
    n = max(128, int(round(dur * sr)))
    sub = pitch_drop_body(int(min(n, 0.35 * sr)), sr, start_hz=175.0, end_hz=44.0, sweep_ms=26, decay_ms=120, drive=1.6)
    steel1 = modal_resonator(n, sr, base_hz=float(rng.uniform(215, 265)), material="steel", decay_s=0.45, brightness=0.82, rng=rng)
    steel2 = fm_inharmonic(n, sr, carrier_hz=float(rng.uniform(520, 680)), mod_ratio=2.41, mod_index_start=6.5, mod_index_end=0.5, decay_s=0.38)
    hit = butter_filter(colored_noise(int(0.04 * sr), "white", rng), sr, "highpass", low_hz=1500.0, order=3) * exp_decay_envelope(int(0.04 * sr), sr, 0.4, 10.0)
    out = make_stereo_micro_width(steel1 * 0.82 + steel2 * 0.52, sr, 1.2, 0.14, rng)
    out[: len(sub)] += make_stereo_micro_width(sub * 0.75, sr, 0.4, 0.05, rng)
    out[: len(hit)] += make_stereo_micro_width(hit * 0.55, sr, 0.2, 0.09, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 1.0, 30.0), -1.2)


def synth_door_metal_slide(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.4
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.maximum(0.0, np.sin(math.pi * np.clip(t / dur, 0.0, 1.0))) ** 0.7
    scrape = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 320.0, 2600.0, 3)
    ring = modal_resonator(n, sr, base_hz=float(rng.uniform(160, 210)), material="steel", decay_s=dur * 0.7, brightness=0.65, rng=rng)
    grind = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 75.0, 320.0, 2)
    stop_clunk = synth_door_metal_clang(sr, min(dur, 0.28), params, rng) * 0.65
    out = make_stereo_micro_width((scrape * 0.72 + grind * 0.65 + ring * 0.30) * env, sr, 1.4, 0.15, rng)
    off = max(0, n - len(stop_clunk))
    out[off:] += stop_clunk[: n - off]
    return normalize_peak(apply_fades(out, sr, 12.0, 25.0), -2.0)


def synth_door_latch_click(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.18
    n = max(64, int(round(dur * sr)))
    out = np.zeros((n, 2), dtype=np.float32)
    # Double mechanical click (bolt release + spring snap)
    c1 = modal_resonator(min(n, int(0.05 * sr)), sr, base_hz=float(rng.uniform(1150, 1450)), material="steel", decay_s=0.018, brightness=0.9, rng=rng)
    c2 = modal_resonator(min(n, int(0.07 * sr)), sr, base_hz=float(rng.uniform(860, 1120)), material="steel", decay_s=0.026, brightness=0.82, rng=rng)
    n1_len = min(n, int(0.018 * sr))
    n1 = butter_filter(colored_noise(n1_len, "white", rng), sr, "highpass", low_hz=1800.0, order=2) * exp_decay_envelope(n1_len, sr, 0.3, 4.5)
    out[: len(c1)] += make_stereo_micro_width(c1 * 0.75, sr, 0.3, 0.08, rng)
    out[: len(n1)] += make_stereo_micro_width(n1 * 0.55, sr, 0.2, 0.08, rng)
    off = min(n - 1, int(0.048 * sr))
    end = min(n, off + len(c2))
    out[off:end] += make_stereo_micro_width(c2[: end - off] * 0.90, sr, 0.4, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 0.5, 6.0), -2.5)


def synth_stone_grind(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.8
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.maximum(0.0, np.sin(math.pi * np.clip(t / dur, 0.0, 1.0))) ** 0.65
    rumble = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 42.0, 195.0, 3)
    grit = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 280.0, 1650.0, 3)
    mod = 0.72 + 0.28 * np.sin(2.0 * math.pi * 3.8 * t + float(rng.uniform(0, 6)))
    chips = granular_scatter(n, sr, grain_count=55, grain_ms=(6, 22), freq_range=(600, 4200), cluster_decay=0.9, material="stone", stereo=True, rng=rng)
    out = make_stereo_micro_width((rumble * 0.95 + grit * 0.65) * mod * env, sr, 1.8, 0.16, rng)
    out += chips * (0.48 * env[:, None])
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.25), sr, 18.0, 45.0), -1.8)


def synth_stone_slab_impact(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.95
    n = max(128, int(round(dur * sr)))
    sub = pitch_drop_body(n, sr, start_hz=110.0, end_hz=28.0, sweep_ms=48, decay_ms=260, harmonic_2=0.35, drive=1.85)
    stone = modal_resonator(n, sr, base_hz=float(rng.uniform(95, 130)), material="stone", decay_s=0.22, brightness=0.52, rng=rng)
    debris = granular_scatter(n, sr, grain_count=42, grain_ms=(5, 22), freq_range=(550, 5800), cluster_decay=2.2, material="stone", stereo=True, rng=rng)
    out = make_stereo_micro_width(sub * 0.95 + stone * 0.72, sr, 0.9, 0.10, rng) + debris * 0.58
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.35), sr, 1.0, 28.0), -1.0)


def synth_chain_rattle(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.85
    n = max(128, int(round(dur * sr)))
    links = granular_scatter(n, sr, grain_count=38, grain_ms=(10, 36), freq_range=(1100, 6200), cluster_decay=1.3, material="steel", stereo=True, rng=rng)
    ring = karplus_strong(n, sr, freq_hz=float(rng.uniform(420, 620)), damping=0.988, brightness=0.82, rng=rng) * 0.25
    out = links * 0.90 + make_stereo_micro_width(ring, sr, 0.9, 0.10, rng)
    return normalize_peak(apply_fades(out, sr, 4.0, 24.0), -2.0)


def synth_lever_pull(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.52
    n = max(128, int(round(dur * sr)))
    out = np.zeros((n, 2), dtype=np.float32)
    # Ratchet clicks followed by heavy lock clunk
    for i in range(4):
        pos = int((0.04 + i * 0.075) * sr)
        if pos >= n - 32:
            break
        ck = modal_resonator(min(n - pos, int(0.05 * sr)), sr, base_hz=880 + i * 110, material="steel", decay_s=0.02, brightness=0.85, rng=rng)
        out[pos : pos + len(ck)] += make_stereo_micro_width(ck * 0.48, sr, 0.4, 0.08, rng)
    clunk_pos = int(0.32 * sr)
    if clunk_pos < n:
        rem = n - clunk_pos
        clunk = pitch_drop_body(rem, sr, start_hz=190, end_hz=58, sweep_ms=22, decay_ms=85, drive=1.4)
        metal = modal_resonator(rem, sr, base_hz=310, material="steel", decay_s=0.11, brightness=0.72, rng=rng)
        out[clunk_pos:] += make_stereo_micro_width(clunk * 0.85 + metal * 0.62, sr, 0.6, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 2.0, 14.0), -2.0)


def synth_gear_clockwork(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 1.2
    n = max(128, int(round(dur * sr)))
    rate_hz = float(params.get("rate_hz", 7.5))
    out = np.zeros((n, 2), dtype=np.float32)
    step = max(int(0.03 * sr), int(round(sr / max(1.0, rate_hz))))
    pos = int(0.02 * sr)
    tick_idx = 0
    while pos < n - int(0.03 * sr):
        base = 1450.0 if tick_idx % 2 == 0 else 1120.0
        ck = modal_resonator(min(n - pos, int(0.045 * sr)), sr, base_hz=base * rng.uniform(0.97, 1.03), material="bronze", decay_s=0.015, brightness=0.85, rng=rng)
        out[pos : pos + len(ck)] += make_stereo_micro_width(ck * (0.75 if tick_idx % 2 == 0 else 0.58), sr, 0.4, 0.06, rng)
        pos += step
        tick_idx += 1
    whir = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 420.0, 1450.0, 3) * 0.16
    out += make_stereo_micro_width(whir, sr, 0.9, 0.08, rng)
    return normalize_peak(apply_fades(out, sr, 8.0, 20.0), -3.0)


MECHANICS_PRESETS: dict[str, tuple[str, Any]] = {
    "door_wood_creak": ("mechanics", synth_door_wood_creak),
    "door_wood_slam": ("mechanics", synth_door_wood_slam),
    "door_metal_clang": ("mechanics", synth_door_metal_clang),
    "door_metal_slide": ("mechanics", synth_door_metal_slide),
    "door_latch_click": ("mechanics", synth_door_latch_click),
    "stone_grind": ("mechanics", synth_stone_grind),
    "stone_slab_impact": ("mechanics", synth_stone_slab_impact),
    "chain_rattle": ("mechanics", synth_chain_rattle),
    "lever_pull": ("mechanics", synth_lever_pull),
    "gear_clockwork": ("mechanics", synth_gear_clockwork),
}
