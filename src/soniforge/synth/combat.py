"""Physical combat, weapon, destruction, and explosion SFX synthesis (14 presets)."""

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


def synth_punch_body(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.30
    n = max(64, int(round(dur * sr)))
    intensity = float(np.clip(params.get("intensity", 0.9), 0.3, 1.5))
    sub = pitch_drop_body(n, sr, start_hz=155, end_hz=44, sweep_ms=26, decay_ms=92, harmonic_2=0.32, drive=1.6)
    slap = butter_filter(colored_noise(int(0.04 * sr), "white", rng), sr, "bandpass", 650, 3800, 3) * exp_decay_envelope(int(0.04 * sr), sr, 0.5, 10.0)
    flesh = butter_filter(colored_noise(int(0.11 * sr), "pink", rng), sr, "bandpass", 180, 950, 3) * exp_decay_envelope(int(0.11 * sr), sr, 1.0, 26.0)
    out = make_stereo_micro_width(sub * 0.90, sr, 0.4, 0.05, rng)
    out[: len(slap)] += make_stereo_micro_width(slap * 0.68, sr, 0.3, 0.08, rng)
    out[: len(flesh)] += make_stereo_micro_width(flesh * 0.55, sr, 0.6, 0.08, rng)
    return normalize_peak(apply_fades(soft_saturate(out * intensity, drive=1.35), sr, 0.8, 12.0), -1.2)


def synth_punch_heavy(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.52
    n = max(128, int(round(dur * sr)))
    base = synth_punch_body(sr, min(dur, 0.35), {"intensity": 1.25}, rng)
    sub = pitch_drop_body(n, sr, start_hz=115, end_hz=28, sweep_ms=42, decay_ms=190, harmonic_2=0.38, drive=2.1)
    crunch = granular_scatter(int(0.16 * sr), sr, grain_count=18, grain_ms=(4, 14), freq_range=(900, 5200), cluster_decay=2.8, stereo=True, rng=rng)
    out = make_stereo_micro_width(sub * 0.95, sr, 0.5, 0.05, rng)
    out[: len(base)] += base * 0.85
    out[: len(crunch)] += crunch * 0.45
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.5), sr, 0.6, 18.0), -1.0)


def synth_slap_sharp(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.20
    n = max(64, int(round(dur * sr)))
    crack = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 1200, 7800, 3) * exp_decay_envelope(n, sr, 0.4, 12.0)
    mid = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 420, 1900, 2) * exp_decay_envelope(n, sr, 0.5, 22.0)
    thump = pitch_drop_body(int(0.06 * sr), sr, start_hz=240, end_hz=85, sweep_ms=14, decay_ms=26, drive=1.4)
    out = make_stereo_micro_width(crack * 0.95 + mid * 0.65, sr, 0.3, 0.10, rng)
    out[: len(thump)] += make_stereo_micro_width(thump * 0.45, sr, 0.2, 0.05, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 0.4, 8.0), -1.2)


def synth_sword_unsheathe(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Metallic sliding scrape + rising resonant blade ring (sching!)."""
    dur = float(duration) if duration is not None else 0.95
    n = max(128, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    u = t / dur
    # Sliding scrape noise filtered through rising metallic formants
    raw = colored_noise(n, "white", rng)
    b1 = butter_filter(raw, sr, "bandpass", 1800, 5400, 3) * np.power(np.sin(math.pi * u), 0.9)
    b2 = butter_filter(raw, sr, "bandpass", 4800, 10500, 3) * np.power(u, 1.4) * np.exp(-3.2 * np.maximum(0.0, u - 0.65))
    # Rising FM blade shimmer
    shimmer = fm_inharmonic(
        n, sr, carrier_hz=float(rng.uniform(1350, 1650)), mod_ratio=2.32,
        mod_index_start=3.2, mod_index_end=0.4, decay_s=dur * 0.55, pitch_bend_ratio=1.28,
    ) * np.power(np.sin(math.pi * np.clip(u * 1.1, 0.0, 1.0)), 1.3)
    ring = modal_resonator(n, sr, base_hz=float(rng.uniform(760, 920)), material="steel", decay_s=0.48, brightness=0.92, rng=rng) * 0.48
    out = make_stereo_micro_width((b1 * 0.72 + b2 * 0.65 + shimmer * 0.58 + ring).astype(np.float32), sr, 1.1, 0.14, rng)
    return normalize_peak(apply_fades(out, sr, 10.0, 35.0), -1.8)


def synth_sword_clash(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """High-energy blade-on-blade impact: spark transient + dual inharmonic steel rings + sub body."""
    dur = float(duration) if duration is not None else 1.25
    n = max(128, int(round(dur * sr)))
    impact = butter_filter(colored_noise(int(0.035 * sr), "white", rng), sr, "highpass", low_hz=2200, order=3) * exp_decay_envelope(int(0.035 * sr), sr, 0.3, 8.0)
    steel_a = modal_resonator(n, sr, base_hz=float(rng.uniform(620, 820)), material="steel", decay_s=0.58, brightness=0.95, rng=rng)
    steel_b = fm_inharmonic(n, sr, carrier_hz=float(rng.uniform(1450, 1950)), mod_ratio=2.76, mod_index_start=7.5, mod_index_end=0.35, decay_s=0.46)
    ring_hi = modal_resonator(n, sr, base_hz=float(rng.uniform(2150, 2700)), material="steel", decay_s=0.35, brightness=0.95, rng=rng)
    body = pitch_drop_body(int(0.14 * sr), sr, start_hz=320, end_hz=95, sweep_ms=14, decay_ms=48, drive=1.5)
    out = make_stereo_micro_width(steel_a * 0.78 + steel_b * 0.68 + ring_hi * 0.45, sr, 1.3, 0.16, rng)
    out[: len(impact)] += make_stereo_micro_width(impact * 0.82, sr, 0.2, 0.12, rng)
    out[: len(body)] += make_stereo_micro_width(body * 0.45, sr, 0.3, 0.05, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 0.5, 40.0), -1.0)


def synth_sword_whoosh(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.36
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = np.clip(t / dur, 0.0, 1.0)
    env = np.maximum(0.0, np.sin(math.pi * u)) ** 1.9
    cut = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 1400, 6800, 3) * (env ** 1.4)
    whistle = fm_inharmonic(n, sr, carrier_hz=float(rng.uniform(820, 1150)), mod_ratio=1.62, mod_index_start=1.8, mod_index_end=0.2, decay_s=dur * 0.6, pitch_bend_ratio=0.72) * env * 0.38
    air = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 280, 1450, 2) * env * 0.72
    st = make_stereo_micro_width(cut * 0.85 + air + whistle, sr, 1.5, 0.16, rng)
    sweep = np.linspace(-0.65, 0.65, n, dtype=np.float32)
    st[:, 0] *= 1.0 - 0.45 * sweep
    st[:, 1] *= 1.0 + 0.45 * sweep
    return normalize_peak(apply_fades(st, sr, 5.0, 16.0), -1.5)


def synth_arrow_release(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.48
    n = max(64, int(round(dur * sr)))
    twang = karplus_strong(min(n, int(0.28 * sr)), sr, freq_hz=float(rng.uniform(135, 175)), damping=0.986, brightness=0.72, rng=rng)
    zip_n = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 1600, 8200, 3) * exp_decay_envelope(n, sr, 2.0, 62.0)
    whoosh = synth_sword_whoosh(sr, min(dur, 0.32), params, rng) * 0.65
    out = make_stereo_micro_width(zip_n * 0.65, sr, 0.8, 0.12, rng)
    out[: len(twang)] += make_stereo_micro_width(twang * 0.85, sr, 0.5, 0.08, rng)
    off = min(n - 1, int(0.03 * sr))
    end = min(n, off + len(whoosh))
    out[off:end] += whoosh[: end - off]
    return normalize_peak(apply_fades(out, sr, 1.0, 18.0), -1.8)


def synth_arrow_impact(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.38
    n = max(64, int(round(dur * sr)))
    thud = pitch_drop_body(min(n, int(0.14 * sr)), sr, start_hz=230, end_hz=68, sweep_ms=16, decay_ms=52, drive=1.55)
    wood = modal_resonator(n, sr, base_hz=float(rng.uniform(210, 290)), material="wood", decay_s=0.09, brightness=0.75, rng=rng)
    twang = karplus_strong(n, sr, freq_hz=float(rng.uniform(240, 340)), damping=0.984, brightness=0.65, rng=rng)
    crack = butter_filter(colored_noise(min(n, int(0.03 * sr)), "white", rng), sr, "bandpass", 1500, 6400, 3) * exp_decay_envelope(min(n, int(0.03 * sr)), sr, 0.3, 8.0)
    out = make_stereo_micro_width(wood * 0.78 + twang * 0.42, sr, 0.8, 0.10, rng)
    out[: len(thud)] += make_stereo_micro_width(thud * 0.88, sr, 0.3, 0.05, rng)
    out[: len(crack)] += make_stereo_micro_width(crack * 0.62, sr, 0.2, 0.09, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 0.5, 12.0), -1.2)


def synth_shield_block(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.85
    n = max(128, int(round(dur * sr)))
    thump = pitch_drop_body(min(n, int(0.28 * sr)), sr, start_hz=175, end_hz=45, sweep_ms=28, decay_ms=115, drive=1.7)
    plate = modal_resonator(n, sr, base_hz=float(rng.uniform(180, 240)), material="bronze", decay_s=0.38, brightness=0.75, rng=rng)
    rim = modal_resonator(n, sr, base_hz=float(rng.uniform(520, 680)), material="steel", decay_s=0.25, brightness=0.85, rng=rng)
    out = make_stereo_micro_width(plate * 0.85 + rim * 0.52, sr, 1.1, 0.14, rng)
    out[: len(thump)] += make_stereo_micro_width(thump * 0.90, sr, 0.4, 0.05, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.35), sr, 0.5, 25.0), -1.0)


def synth_glass_shatter(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """High-density modal glass shards cascading in stereo after an initial impact crack."""
    dur = float(duration) if duration is not None else 1.25
    n = max(128, int(round(dur * sr)))
    crash_n = min(n, int(0.08 * sr))
    crash = butter_filter(colored_noise(crash_n, "white", rng), sr, "highpass", low_hz=2000, order=3) * exp_decay_envelope(crash_n, sr, 0.4, 22.0)
    big_n = min(n, int(0.45 * sr))
    big_panes = granular_scatter(big_n, sr, grain_count=28, grain_ms=(22, 65), freq_range=(1800, 6500), cluster_decay=2.4, material="glass", stereo=True, rng=rng)
    tinkle = granular_scatter(n, sr, grain_count=72, grain_ms=(14, 52), freq_range=(2800, 10500), cluster_decay=1.35, material="glass", stereo=True, rng=rng)
    out = tinkle * 0.85
    out[: len(big_panes)] += big_panes * 0.95
    out[: len(crash)] += make_stereo_micro_width(crash * 0.72, sr, 0.3, 0.14, rng)
    return normalize_peak(apply_fades(out, sr, 0.5, 35.0), -1.2)


def synth_wood_splinter(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.72
    n = max(128, int(round(dur * sr)))
    snap = butter_filter(colored_noise(int(0.05 * sr), "white", rng), sr, "bandpass", 900, 5400, 3) * exp_decay_envelope(int(0.05 * sr), sr, 0.4, 14.0)
    thump = pitch_drop_body(int(0.18 * sr), sr, start_hz=170, end_hz=52, sweep_ms=22, decay_ms=65, drive=1.5)
    splinters = granular_scatter(n, sr, grain_count=36, grain_ms=(8, 32), freq_range=(420, 4200), cluster_decay=2.0, material="wood", stereo=True, rng=rng)
    out = splinters * 0.95
    out[: len(snap)] += make_stereo_micro_width(snap * 0.80, sr, 0.3, 0.10, rng)
    out[: len(thump)] += make_stereo_micro_width(thump * 0.72, sr, 0.4, 0.05, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.25), sr, 0.6, 20.0), -1.2)


def synth_body_fall(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.78
    n = max(128, int(round(dur * sr)))
    # Primary heavy torso drop + secondary limb bounce 180ms later
    h1 = pitch_drop_body(int(0.32 * sr), sr, start_hz=120, end_hz=32, sweep_ms=38, decay_ms=145, drive=1.75)
    h2 = pitch_drop_body(int(0.22 * sr), sr, start_hz=135, end_hz=42, sweep_ms=28, decay_ms=85, drive=1.35) * 0.58
    thud_n = butter_filter(colored_noise(int(0.14 * sr), "pink", rng), sr, "bandpass", 120, 1400, 2) * exp_decay_envelope(int(0.14 * sr), sr, 1.0, 35.0)
    debris = granular_scatter(n, sr, grain_count=26, grain_ms=(6, 18), freq_range=(600, 4800), cluster_decay=1.8, stereo=True, rng=rng) * 0.42
    out = debris
    out[: len(h1)] += make_stereo_micro_width(h1 * 0.95, sr, 0.5, 0.06, rng)
    out[: len(thud_n)] += make_stereo_micro_width(thud_n * 0.62, sr, 0.6, 0.08, rng)
    off = min(n - 1, int(0.19 * sr))
    end = min(n, off + len(h2))
    out[off:end] += make_stereo_micro_width(h2[: end - off], sr, 0.7, 0.08, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.3), sr, 1.0, 24.0), -1.2)


def synth_explosion_cinematic(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """5-layer cinematic explosion: crack transient + sub shockwave + roaring fire tail + debris scatter + low rumble."""
    dur = float(duration) if duration is not None else 2.6
    n = max(256, int(round(dur * sr)))
    intensity = float(np.clip(params.get("intensity", 1.0), 0.4, 1.5))
    crack = butter_filter(colored_noise(int(0.09 * sr), "white", rng), sr, "highpass", low_hz=900, order=3) * exp_decay_envelope(int(0.09 * sr), sr, 0.4, 18.0)
    sub = pitch_drop_body(n, sr, start_hz=118.0, end_hz=26.0, sweep_ms=85, decay_ms=dur * 380.0, harmonic_2=0.42, drive=2.3)
    roar = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 45.0, 480.0, 3) * exp_decay_envelope(n, sr, 8.0, dur * 340.0)
    fire_mid = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 280.0, 2400.0, 3) * exp_decay_envelope(n, sr, 14.0, dur * 260.0)
    debris = granular_scatter(n, sr, grain_count=65, grain_ms=(6, 26), freq_range=(700, 6800), cluster_decay=1.6, material="stone", stereo=True, rng=rng)
    out = make_stereo_micro_width(sub * 0.95 + roar * 0.88 + fire_mid * 0.58, sr, 2.0, 0.22, rng)
    out[: len(crack)] += make_stereo_micro_width(crack * 0.90, sr, 0.3, 0.14, rng)
    off = min(n - 1, int(0.08 * sr))
    out[off:] += debris[: n - off] * 0.42
    return normalize_peak(apply_fades(soft_saturate(out * intensity, drive=1.55), sr, 0.5, 90.0), -1.0)


def synth_gunshot_cinematic(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    """Layered gunshot: supersonic whip crack + mechanical bolt + punchy mid blast + decaying tail."""
    dur = float(duration) if duration is not None else 1.15
    n = max(128, int(round(dur * sr)))
    whip = butter_filter(colored_noise(int(0.035 * sr), "white", rng), sr, "bandpass", 1800, 11000, 3) * exp_decay_envelope(int(0.035 * sr), sr, 0.2, 6.5)
    blast = butter_filter(colored_noise(int(0.28 * sr), "pink", rng), sr, "bandpass", 180, 3600, 3) * exp_decay_envelope(int(0.28 * sr), sr, 0.4, 48.0)
    punch = pitch_drop_body(int(0.22 * sr), sr, start_hz=240, end_hz=48, sweep_ms=16, decay_ms=65, drive=2.0)
    tail = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 85, 1100, 2) * exp_decay_envelope(n, sr, 8.0, dur * 280.0)
    bolt = modal_resonator(int(0.06 * sr), sr, base_hz=1650, material="steel", decay_s=0.018, brightness=0.9, rng=rng) * 0.35
    out = make_stereo_micro_width(tail * 0.52, sr, 2.2, 0.20, rng)
    out[: len(whip)] += make_stereo_micro_width(whip * 0.95, sr, 0.2, 0.10, rng)
    out[: len(blast)] += make_stereo_micro_width(blast * 0.88, sr, 0.5, 0.12, rng)
    out[: len(punch)] += make_stereo_micro_width(punch * 0.82, sr, 0.3, 0.05, rng)
    off = min(n - 1, int(0.045 * sr))
    end = min(n, off + len(bolt))
    out[off:end] += make_stereo_micro_width(bolt[: end - off], sr, 0.3, 0.08, rng)
    return normalize_peak(apply_fades(soft_saturate(out, drive=1.65), sr, 0.2, 40.0), -1.0)


COMBAT_PRESETS: dict[str, tuple[str, Any]] = {
    "punch_body": ("combat", synth_punch_body),
    "punch_heavy": ("combat", synth_punch_heavy),
    "slap_sharp": ("combat", synth_slap_sharp),
    "sword_unsheathe": ("combat", synth_sword_unsheathe),
    "sword_clash": ("combat", synth_sword_clash),
    "sword_whoosh": ("combat", synth_sword_whoosh),
    "arrow_release": ("combat", synth_arrow_release),
    "arrow_impact": ("combat", synth_arrow_impact),
    "shield_block": ("combat", synth_shield_block),
    "glass_shatter": ("combat", synth_glass_shatter),
    "wood_splinter": ("combat", synth_wood_splinter),
    "body_fall": ("combat", synth_body_fall),
    "explosion_cinematic": ("combat", synth_explosion_cinematic),
    "gunshot_cinematic": ("combat", synth_gunshot_cinematic),
}
