"""Physical Foley synthesis: 7 surface footsteps + human body/cloth Foley (13 presets)."""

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


def _heel_toe_mix(
    sr: int,
    heel: np.ndarray,
    toe: np.ndarray,
    heel_toe_gap_ms: float,
    total_n: int,
) -> np.ndarray:
    out = np.zeros((total_n, 2), dtype=np.float32)
    h_end = min(total_n, heel.shape[0])
    out[:h_end] += heel[:h_end]
    gap = max(0, int(round(heel_toe_gap_ms * sr / 1000.0)))
    if gap < total_n:
        t_end = min(total_n, gap + toe.shape[0])
        out[gap:t_end] += toe[: t_end - gap]
    return out


def synth_footstep(
    surface: str,
    sr: int,
    duration: float | None,
    params: dict[str, Any],
    rng: np.random.RandomState,
) -> np.ndarray:
    """Two-stage physical heel-strike + toe-roll footstep tailored to 7 ground surfaces."""
    intensity = float(np.clip(params.get("intensity", 0.75), 0.15, 1.5))
    size = float(np.clip(params.get("size", 1.0), 0.5, 1.8))
    brightness = float(np.clip(params.get("brightness", 0.55), 0.1, 1.0))
    gait = str(params.get("gait", "walk")).lower()  # sneak | walk | jog | run | sprint
    gap_base = {"sneak": 58.0, "walk": 42.0, "jog": 28.0, "run": 20.0, "sprint": 14.0}.get(gait, 38.0)
    gap_ms = float(params.get("heel_toe_gap_ms", gap_base * rng.uniform(0.85, 1.15)))

    dur = float(duration) if duration is not None else (0.36 if surface in ("water", "gravel", "snow") else 0.24)
    n = max(int(0.12 * sr), int(round(dur * sr)))
    p_shift = float(rng.uniform(0.92, 1.09)) / math.sqrt(size)

    # Low impact thump shared across surfaces (weighted by surface density)
    thump_len = min(n, int(0.11 * sr))
    if surface == "concrete":
        thump = pitch_drop_body(thump_len, sr, start_hz=155 * p_shift, end_hz=48 * p_shift, sweep_ms=18, decay_ms=42, drive=1.35)
        crack = butter_filter(colored_noise(int(0.032 * sr), "white", rng), sr, "bandpass", 1100 * p_shift, 4600 * (0.7 + 0.5 * brightness), 3)
        crack *= exp_decay_envelope(len(crack), sr, attack_ms=0.6, tau_ms=9.0)
        grit = granular_scatter(int(0.09 * sr), sr, grain_count=10, grain_ms=(3, 9), freq_range=(2200, 7500), cluster_decay=2.8, stereo=True, rng=rng)
        heel = make_stereo_micro_width(thump * 0.78, sr, 0.4, 0.05, rng)
        heel[: len(crack)] += make_stereo_micro_width(crack * 0.62, sr, 0.2, 0.08, rng)
        heel[: len(grit)] += grit * 0.28
        toe_m = modal_resonator(int(0.075 * sr), sr, base_hz=310 * p_shift, material="concrete", decay_s=0.032, brightness=brightness, rng=rng)
        toe = make_stereo_micro_width(toe_m * 0.42, sr, 0.5, 0.06, rng)

    elif surface == "gravel":
        thump = pitch_drop_body(thump_len, sr, start_hz=130 * p_shift, end_hz=44 * p_shift, sweep_ms=24, decay_ms=55, drive=1.2)
        crunch1 = granular_scatter(int(0.16 * sr), sr, grain_count=34, grain_ms=(4, 15), freq_range=(1200, 8200), cluster_decay=1.6, material="stone", stereo=True, rng=rng)
        crunch2 = granular_scatter(int(0.18 * sr), sr, grain_count=28, grain_ms=(5, 18), freq_range=(900, 6800), cluster_decay=1.3, stereo=True, rng=rng)
        heel = np.zeros((max(len(thump), len(crunch1)), 2), dtype=np.float32)
        heel[: len(thump)] += make_stereo_micro_width(thump * 0.48, sr, 0.5, 0.06, rng)
        heel[: len(crunch1)] += crunch1 * 0.85
        toe = crunch2 * 0.72

    elif surface == "wood":
        thump = pitch_drop_body(thump_len, sr, start_hz=175 * p_shift, end_hz=64 * p_shift, sweep_ms=22, decay_ms=68, drive=1.25)
        board = modal_resonator(int(0.15 * sr), sr, base_hz=145 * p_shift, material="hollow_wood", decay_s=0.095, brightness=brightness, rng=rng)
        tap = butter_filter(colored_noise(int(0.025 * sr), "white", rng), sr, "bandpass", 900, 3400, 2) * exp_decay_envelope(int(0.025 * sr), sr, 0.5, 7.0)
        heel = np.zeros((max(len(thump), len(board)), 2), dtype=np.float32)
        heel[: len(thump)] += make_stereo_micro_width(thump * 0.65, sr, 0.5, 0.06, rng)
        heel[: len(board)] += make_stereo_micro_width(board * 0.82, sr, 0.9, 0.09, rng)
        heel[: len(tap)] += make_stereo_micro_width(tap * 0.35, sr, 0.3, 0.05, rng)
        toe_b = modal_resonator(int(0.11 * sr), sr, base_hz=185 * p_shift, material="wood", decay_s=0.065, brightness=brightness, rng=rng)
        toe = make_stereo_micro_width(toe_b * 0.55, sr, 0.7, 0.07, rng)

    elif surface == "metal":
        thump = pitch_drop_body(thump_len, sr, start_hz=210 * p_shift, end_hz=72 * p_shift, sweep_ms=16, decay_ms=52, drive=1.4)
        clang = modal_resonator(int(0.22 * sr), sr, base_hz=290 * p_shift, material="steel", decay_s=0.14, brightness=min(1.0, brightness + 0.25), rng=rng)
        ping = modal_resonator(int(0.18 * sr), sr, base_hz=740 * p_shift, material="steel", decay_s=0.08, brightness=0.85, rng=rng)
        heel = np.zeros((len(clang), 2), dtype=np.float32)
        heel[: len(thump)] += make_stereo_micro_width(thump * 0.58, sr, 0.4, 0.05, rng)
        heel += make_stereo_micro_width(clang * 0.78, sr, 1.0, 0.12, rng)
        heel[: len(ping)] += make_stereo_micro_width(ping * 0.34, sr, 0.6, 0.10, rng)
        toe = make_stereo_micro_width(
            modal_resonator(int(0.14 * sr), sr, base_hz=420 * p_shift, material="steel", decay_s=0.08, brightness=0.75, rng=rng) * 0.48,
            sr, 0.8, 0.08, rng,
        )

    elif surface == "sand":
        thump = pitch_drop_body(thump_len, sr, start_hz=95 * p_shift, end_hz=36 * p_shift, sweep_ms=34, decay_ms=65, drive=1.1)
        shh1 = butter_filter(colored_noise(int(0.15 * sr), "pink", rng), sr, "bandpass", 1200, 6200, 2) * exp_decay_envelope(int(0.15 * sr), sr, 14.0, 48.0)
        grains = granular_scatter(int(0.16 * sr), sr, grain_count=26, grain_ms=(4, 14), freq_range=(2400, 9000), cluster_decay=1.3, stereo=True, rng=rng)
        heel = np.zeros((max(len(thump), len(grains)), 2), dtype=np.float32)
        heel[: len(thump)] += make_stereo_micro_width(thump * 0.45, sr, 0.5, 0.05, rng)
        heel[: len(shh1)] += make_stereo_micro_width(shh1 * 0.68, sr, 1.2, 0.14, rng)
        heel[: len(grains)] += grains * 0.42
        shh2 = butter_filter(colored_noise(int(0.14 * sr), "pink", rng), sr, "bandpass", 1600, 7000, 2) * exp_decay_envelope(int(0.14 * sr), sr, 18.0, 42.0)
        toe = make_stereo_micro_width(shh2 * 0.58, sr, 1.3, 0.15, rng)

    elif surface == "water":
        plop = pitch_drop_body(int(0.08 * sr), sr, start_hz=320 * p_shift, end_hz=120 * p_shift, sweep_ms=26, decay_ms=38, drive=1.1)
        splash = butter_filter(colored_noise(int(0.24 * sr), "white", rng), sr, "bandpass", 700, 7800, 2) * exp_decay_envelope(int(0.24 * sr), sr, 6.0, 75.0)
        drops = granular_scatter(int(0.28 * sr), sr, grain_count=32, grain_ms=(6, 22), freq_range=(1100, 6500), cluster_decay=1.2, stereo=True, rng=rng)
        heel = np.zeros((len(drops), 2), dtype=np.float32)
        heel[: len(plop)] += make_stereo_micro_width(plop * 0.45, sr, 0.5, 0.06, rng)
        heel[: len(splash)] += make_stereo_micro_width(splash * 0.72, sr, 1.4, 0.16, rng)
        heel += drops * 0.65
        toe = granular_scatter(int(0.18 * sr), sr, grain_count=18, grain_ms=(6, 18), freq_range=(1400, 7200), cluster_decay=1.4, stereo=True, rng=rng) * 0.55

    else:  # snow
        thump = pitch_drop_body(thump_len, sr, start_hz=110 * p_shift, end_hz=38 * p_shift, sweep_ms=30, decay_ms=60, drive=1.1)
        crunch = granular_scatter(int(0.22 * sr), sr, grain_count=46, grain_ms=(5, 16), freq_range=(1800, 9500), cluster_decay=1.1, stereo=True, rng=rng)
        squeak = butter_filter(colored_noise(int(0.18 * sr), "white", rng), sr, "bandpass", 2800 * p_shift, 4400 * p_shift, 4) * exp_decay_envelope(int(0.18 * sr), sr, 18.0, 65.0)
        heel = np.zeros((len(crunch), 2), dtype=np.float32)
        heel[: len(thump)] += make_stereo_micro_width(thump * 0.40, sr, 0.5, 0.05, rng)
        heel += crunch * 0.78
        heel[: len(squeak)] += make_stereo_micro_width(squeak * 0.46, sr, 1.0, 0.12, rng)
        toe = granular_scatter(int(0.14 * sr), sr, grain_count=20, grain_ms=(4, 14), freq_range=(2200, 8800), cluster_decay=1.2, stereo=True, rng=rng) * 0.52

    mix = _heel_toe_mix(sr, heel, toe, gap_ms, n)
    # Soft intensity shaping (harder hits slightly brighter & fuller)
    if intensity > 1.0:
        mix = soft_saturate(mix, drive=1.0 + (intensity - 1.0) * 1.4)
    mix = apply_fades(mix, sr, fade_in_ms=1.0, fade_out_ms=8.0)
    return normalize_peak(mix, target_dbfs=-2.5 + min(1.5, (intensity - 0.75) * 4.0))


def synth_cloth_rustle(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.42
    n = max(64, int(round(dur * sr)))
    brightness = float(np.clip(params.get("brightness", 0.55), 0.1, 1.0))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Two-phase rub envelope
    env = (
        np.exp(-((t - dur * 0.28) / (dur * 0.18)) ** 2)
        + 0.75 * np.exp(-((t - dur * 0.65) / (dur * 0.22)) ** 2)
    ).astype(np.float32)
    n1 = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 650.0, 3200.0 + 2800.0 * brightness, 3)
    n2 = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 2400.0, 7200.0, 2) * 0.35
    mono = (n1 + n2) * env
    return normalize_peak(apply_fades(make_stereo_micro_width(mono, sr, 1.4, 0.16, rng), sr, 6.0, 14.0), -4.0)


def synth_cloth_whoosh(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.38
    n = max(64, int(round(dur * sr)))
    intensity = float(np.clip(params.get("intensity", 0.85), 0.2, 1.5))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.maximum(0.0, np.sin(math.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.7
    low = butter_filter(colored_noise(n, "brown", rng), sr, "bandpass", 140.0, 620.0, 2) * (env ** 1.3)
    mid = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 550.0, 2600.0, 3) * env
    air = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 2400.0, 6800.0, 2) * (env ** 2.1)
    mono = (low * 0.75 + mid * 0.90 + air * 0.45) * intensity
    st = make_stereo_micro_width(mono, sr, 1.8, 0.18, rng)
    # Subtle left-to-right stereo motion across the whoosh
    pan_sweep = np.linspace(-0.4, 0.4, n, dtype=np.float32)
    st[:, 0] *= 1.0 - 0.35 * pan_sweep
    st[:, 1] *= 1.0 + 0.35 * pan_sweep
    return normalize_peak(apply_fades(st, sr, 8.0, 18.0), -2.5)


def synth_leather_creak(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.55
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Stick-slip micro-pulses modulating a warm resonant filter
    rate = 28.0 + 38.0 * np.sin(math.pi * t / dur)
    pulses = np.sin(2.0 * math.pi * np.cumsum(rate) / float(sr))
    slip = np.maximum(0.0, pulses) ** 4.0
    carrier = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 320.0, 1450.0, 3)
    body = modal_resonator(n, sr, base_hz=float(rng.uniform(210, 290)), material="wood", decay_s=0.12, brightness=0.45, rng=rng)
    env = np.maximum(0.0, np.sin(math.pi * np.clip(t / dur, 0.0, 1.0))) ** 1.3
    mono = (carrier * (0.45 + 0.95 * slip) + body * 0.32) * env
    return normalize_peak(apply_fades(make_stereo_micro_width(mono.astype(np.float32), sr, 1.0, 0.12, rng), sr, 6.0, 12.0), -3.5)


def synth_heartbeat(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.95
    n = max(128, int(round(dur * sr)))
    out = np.zeros((n, 2), dtype=np.float32)
    # Lub (S1) + Dub (S2) dual low-frequency damped thumps
    b1 = pitch_drop_body(int(0.24 * sr), sr, start_hz=88.0, end_hz=36.0, sweep_ms=32, decay_ms=95, harmonic_2=0.18, drive=1.35)
    b1 = butter_filter(b1, sr, "lowpass", high_hz=175.0, order=3)
    b2 = pitch_drop_body(int(0.20 * sr), sr, start_hz=104.0, end_hz=42.0, sweep_ms=26, decay_ms=75, harmonic_2=0.22, drive=1.25)
    b2 = butter_filter(b2, sr, "lowpass", high_hz=210.0, order=3) * 0.78
    st1 = make_stereo_micro_width(b1, sr, 0.5, 0.04, rng)
    st2 = make_stereo_micro_width(b2, sr, 0.5, 0.04, rng)
    out[: min(n, len(st1))] += st1[: min(n, len(st1))]
    off2 = int(0.27 * sr)
    if off2 < n:
        end2 = min(n, off2 + len(st2))
        out[off2:end2] += st2[: end2 - off2]
    return normalize_peak(apply_fades(out, sr, 4.0, 16.0), -2.0)


def synth_breath_gasp(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.48
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Rapid vocal-tract inhale envelope with twin formant bands (650Hz & 1950Hz)
    env = np.power(np.sin(math.pi * np.clip(t / dur, 0.0, 1.0)), 1.4) * np.exp(-1.2 * (t / dur))
    raw = colored_noise(n, "pink", rng)
    f1 = butter_filter(raw, sr, "bandpass", 480.0, 920.0, 3) * 0.85
    f2 = butter_filter(raw, sr, "bandpass", 1500.0, 2650.0, 3) * 0.72
    air = butter_filter(colored_noise(n, "white", rng), sr, "bandpass", 3200.0, 6500.0, 2) * 0.25
    mono = (f1 + f2 + air) * env
    return normalize_peak(apply_fades(make_stereo_micro_width(mono, sr, 0.7, 0.08, rng), sr, 10.0, 24.0), -3.5)


def synth_body_land_heavy(sr: int, duration: float | None, params: dict[str, Any], rng: np.random.RandomState) -> np.ndarray:
    dur = float(duration) if duration is not None else 0.45
    n = max(128, int(round(dur * sr)))
    intensity = float(np.clip(params.get("intensity", 1.0), 0.3, 1.5))
    sub = pitch_drop_body(n, sr, start_hz=125.0, end_hz=32.0, sweep_ms=36, decay_ms=145, harmonic_2=0.32, drive=1.7)
    slap = butter_filter(colored_noise(int(0.06 * sr), "pink", rng), sr, "bandpass", 350.0, 2800.0, 3) * exp_decay_envelope(int(0.06 * sr), sr, 0.8, 16.0)
    gravel = granular_scatter(int(0.28 * sr), sr, grain_count=24, grain_ms=(4, 16), freq_range=(700, 5200), cluster_decay=2.2, stereo=True, rng=rng)
    cloth = synth_cloth_rustle(sr, min(dur, 0.30), {"brightness": 0.45}, rng)
    out = np.zeros((n, 2), dtype=np.float32)
    out += make_stereo_micro_width(sub * 0.92, sr, 0.4, 0.05, rng)
    out[: len(slap)] += make_stereo_micro_width(slap * 0.65, sr, 0.3, 0.08, rng)
    out[: min(n, len(gravel))] += gravel[: min(n, len(gravel))] * 0.45
    off_c = min(n - 1, int(0.025 * sr))
    end_c = min(n, off_c + len(cloth))
    out[off_c:end_c] += cloth[: end_c - off_c] * 0.38
    return normalize_peak(apply_fades(soft_saturate(out * intensity, drive=1.25), sr, 1.0, 14.0), -1.5)


FOLEY_PRESETS: dict[str, tuple[str, Any]] = {
    "footstep_concrete": ("foley", lambda sr, d, p, r: synth_footstep("concrete", sr, d, p, r)),
    "footstep_gravel": ("foley", lambda sr, d, p, r: synth_footstep("gravel", sr, d, p, r)),
    "footstep_wood": ("foley", lambda sr, d, p, r: synth_footstep("wood", sr, d, p, r)),
    "footstep_metal": ("foley", lambda sr, d, p, r: synth_footstep("metal", sr, d, p, r)),
    "footstep_sand": ("foley", lambda sr, d, p, r: synth_footstep("sand", sr, d, p, r)),
    "footstep_water": ("foley", lambda sr, d, p, r: synth_footstep("water", sr, d, p, r)),
    "footstep_snow": ("foley", lambda sr, d, p, r: synth_footstep("snow", sr, d, p, r)),
    "cloth_rustle": ("foley", synth_cloth_rustle),
    "cloth_whoosh": ("foley", synth_cloth_whoosh),
    "leather_creak": ("foley", synth_leather_creak),
    "heartbeat": ("foley", synth_heartbeat),
    "breath_gasp": ("foley", synth_breath_gasp),
    "body_land_heavy": ("foley", synth_body_land_heavy),
}
