"""Memory-safe multi-layer stereo soundscape generator with organic micro-detail scatter (12 presets)."""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, db_to_linear
from ..core.types import SoundscapeSpanSpec, ValidationError
from ..synth.primitives import butter_filter, colored_noise, granular_scatter, modal_resonator

# 12 curated multi-layer cinematic soundscapes (each combines multi-band stereo beds + slow modulation + optional micro-events)
SOUNDSCAPE_PRESETS: dict[str, dict[str, Any]] = {
    "desert_wind": {
        "bands": [(185.0, 120.0, 1.0), (460.0, 180.0, 0.36), (1150.0, 420.0, 0.12)],
        "gain": 0.24,
        "mod_rates": [(0.13, 0.28, 0.0), (0.29, 0.14, 0.9)],
        "micro_detail": "sand_whisper",
        "stereo_delay_ms": 3.5,
    },
    "night_city": {
        "bands": [(88.0, 52.0, 1.0), (240.0, 140.0, 0.52), (920.0, 480.0, 0.18)],
        "gain": 0.20,
        "mod_rates": [(0.08, 0.15, 0.2), (0.23, 0.09, 1.5)],
        "micro_detail": "distant_traffic",
        "stereo_delay_ms": 4.2,
    },
    "rain_storm": {
        "bands": [(240.0, 160.0, 0.55), (1400.0, 950.0, 0.95), (4200.0, 2200.0, 0.70)],
        "gain": 0.26,
        "mod_rates": [(0.11, 0.18, 0.3), (0.37, 0.08, 2.1)],
        "micro_detail": "rain_drops",
        "stereo_delay_ms": 2.8,
    },
    "hearth_interior": {
        "bands": [(78.0, 48.0, 1.0), (210.0, 115.0, 0.38), (620.0, 280.0, 0.14)],
        "gain": 0.17,
        "mod_rates": [(0.17, 0.20, 0.4)],
        "micro_detail": "fire_embers",
        "stereo_delay_ms": 2.4,
    },
    "forest_day": {
        "bands": [(320.0, 210.0, 0.65), (1250.0, 720.0, 0.72), (3400.0, 1400.0, 0.34)],
        "gain": 0.18,
        "mod_rates": [(0.15, 0.24, 0.5), (0.33, 0.11, 1.9)],
        "micro_detail": "forest_breeze",
        "stereo_delay_ms": 3.8,
    },
    "dungeon_cavern": {
        "bands": [(58.0, 36.0, 1.0), (145.0, 75.0, 0.58), (380.0, 160.0, 0.20)],
        "gain": 0.20,
        "mod_rates": [(0.07, 0.18, 0.1), (0.19, 0.10, 1.2)],
        "micro_detail": "cave_drips",
        "stereo_delay_ms": 5.0,
    },
    "ocean_shore": {
        "bands": [(140.0, 95.0, 0.85), (680.0, 480.0, 0.82), (2600.0, 1400.0, 0.45)],
        "gain": 0.24,
        "mod_rates": [(0.11, 0.44, 0.0), (0.22, 0.16, 1.6)],
        "micro_detail": "surf_foam",
        "stereo_delay_ms": 4.5,
    },
    "cyberpunk_alley": {
        "bands": [(60.0, 18.0, 0.72), (120.0, 40.0, 0.85), (620.0, 360.0, 0.45), (2800.0, 1400.0, 0.30)],
        "gain": 0.21,
        "mod_rates": [(0.14, 0.14, 0.6), (0.41, 0.08, 0.2)],
        "micro_detail": "neon_drizzle",
        "stereo_delay_ms": 3.4,
    },
    "battlefield_distant": {
        "bands": [(68.0, 45.0, 1.0), (220.0, 130.0, 0.68), (850.0, 480.0, 0.30)],
        "gain": 0.24,
        "mod_rates": [(0.12, 0.22, 0.7), (0.31, 0.14, 2.4)],
        "micro_detail": "distant_rumble",
        "stereo_delay_ms": 4.8,
    },
    "spaceship_bridge": {
        "bands": [(55.0, 22.0, 0.92), (138.0, 58.0, 0.76), (480.0, 210.0, 0.28), (2200.0, 900.0, 0.12)],
        "gain": 0.18,
        "mod_rates": [(0.09, 0.10, 0.0), (0.27, 0.06, 1.1)],
        "micro_detail": "hull_hum",
        "stereo_delay_ms": 3.0,
    },
    "room_tone_quiet": {
        "bands": [(95.0, 62.0, 0.85), (290.0, 175.0, 0.35), (920.0, 450.0, 0.12)],
        "gain": 0.10,
        "mod_rates": [(0.06, 0.08, 0.2)],
        "micro_detail": None,
        "stereo_delay_ms": 2.2,
    },
    "high_wind": {
        "bands": [(280.0, 195.0, 1.0), (760.0, 320.0, 0.58), (1950.0, 820.0, 0.28)],
        "gain": 0.30,
        "mod_rates": [(0.22, 0.28, 0.2), (0.49, 0.15, 1.5)],
        "micro_detail": "sand_whisper",
        "stereo_delay_ms": 3.6,
    },
}

# Backwards-compatible aliases for CineForge's original 5 ambience kinds
SOUNDSCAPE_ALIASES: dict[str, str] = {
    "rain_soft": "rain_storm",
    "night_air": "room_tone_quiet",
}


def resolve_soundscape_name(kind: str) -> str:
    k = kind.strip().lower()
    k = SOUNDSCAPE_ALIASES.get(k, k)
    if k not in SOUNDSCAPE_PRESETS:
        raise ValidationError(
            f"Unknown soundscape preset '{kind}'. Available: {sorted(SOUNDSCAPE_PRESETS)}"
        )
    return k


def _chunked_stereo_bed(
    n_samples: int,
    spec: dict[str, Any],
    sr: int,
    brightness: float,
    rng: np.random.RandomState,
    block_sec: float = 4.0,
) -> np.ndarray:
    """Memory-safe 50% overlap-add stereo filtered noise bed (decorrelated L/R channels)."""
    block = 1
    while block < int(block_sec * sr):
        block <<= 1
    hop = block // 2
    win = np.hanning(block).astype(np.float32)

    freqs = np.fft.rfftfreq(block, d=1.0 / sr).astype(np.float32)
    shape = np.zeros_like(freqs)
    b_shift = 0.72 + 0.56 * float(np.clip(brightness, 0.0, 1.0))
    for center, bw, w in spec["bands"]:
        c_hz = float(center) * b_shift
        shape += float(w) * np.exp(-0.5 * ((freqs - c_hz) / max(8.0, float(bw))) ** 2)
    shape[0] = 0.0

    out = np.zeros((n_samples + block, 2), dtype=np.float32)
    pos = 0
    while pos < n_samples:
        # Independent L/R excitations blended 55% common / 45% decorrelated -> natural stereo correlation ~+0.55
        common = rng.randn(block).astype(np.float32)
        side_l = rng.randn(block).astype(np.float32)
        side_r = rng.randn(block).astype(np.float32)
        exc_l = 0.72 * common + 0.45 * side_l
        exc_r = 0.72 * common + 0.45 * side_r
        fl = np.fft.irfft(np.fft.rfft(exc_l) * shape, n=block).astype(np.float32)
        fr = np.fft.irfft(np.fft.rfft(exc_r) * shape, n=block).astype(np.float32)
        out[pos : pos + block, 0] += fl * win
        out[pos : pos + block, 1] += fr * win
        pos += hop

    sig = out[:n_samples]
    peak = float(np.percentile(np.abs(sig), 99.5)) if n_samples > 16 else 1.0
    if peak > 1e-6:
        sig = sig / peak

    # Slow organic gust / breathing modulation (slightly phase-offset L/R)
    t_arr = np.arange(n_samples, dtype=np.float32) / float(sr)
    mods = spec["mod_rates"]
    base_m = max(0.28, 1.0 - sum(amp for _, amp, _ in mods))
    mod_l = np.full(n_samples, base_m, dtype=np.float32)
    mod_r = np.full(n_samples, base_m, dtype=np.float32)
    for hz, amp, ph in mods:
        mod_l += float(amp) * np.sin(2.0 * math.pi * float(hz) * t_arr + float(ph))
        mod_r += float(amp) * np.sin(2.0 * math.pi * float(hz) * t_arr + float(ph) + 0.35)

    sig[:, 0] *= mod_l
    sig[:, 1] *= mod_r
    return (sig * float(spec["gain"])).astype(np.float32)


def _add_micro_detail_layer(
    bed: np.ndarray,
    detail: str | None,
    sr: int,
    density: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Layer organic stochastic ambient events (embers, drips, raindrops, distant rumbles) over bed."""
    if not detail or density <= 0.05 or bed.shape[0] < int(0.15 * sr):
        return bed
    n = bed.shape[0]
    dur = n / float(sr)
    out = bed.copy()

    if detail == "fire_embers":
        cnt = max(4, int(dur * 14 * density))
        pops = granular_scatter(n, sr, grain_count=cnt, grain_ms=(2, 9), freq_range=(2200, 10500), cluster_decay=0.9, stereo=True, rng=rng)
        out += pops * 0.14
    elif detail in ("rain_drops", "neon_drizzle"):
        cnt = max(8, int(dur * 28 * density))
        drops = granular_scatter(n, sr, grain_count=cnt, grain_ms=(3, 12), freq_range=(1800, 9200), cluster_decay=0.95, stereo=True, rng=rng)
        out += drops * (0.16 if detail == "rain_drops" else 0.11)
        if detail == "neon_drizzle":
            t = np.arange(n, dtype=np.float32) / float(sr)
            buzz = (0.6 * np.sin(2.0 * math.pi * 120.0 * t) + 0.3 * np.sin(2.0 * math.pi * 240.0 * t)) * 0.025
            out[:, 0] += buzz
            out[:, 1] += buzz * 0.85
    elif detail == "cave_drips":
        n_drips = max(1, int(dur * 0.75 * density))
        for _ in range(n_drips):
            pos = int(rng.uniform(0.05, 0.92) * n)
            d_len = min(n - pos, int(0.14 * sr))
            if d_len < 64:
                continue
            t = np.arange(d_len, dtype=np.float64) / float(sr)
            f0 = float(rng.uniform(820, 1450))
            ft = f0 * (1.0 + 1.15 * (1.0 - np.exp(-t / 0.015)))
            ph = 2.0 * math.pi * np.cumsum(ft) / float(sr)
            drip = (np.sin(ph) * np.exp(-t / 0.016)).astype(np.float32) * float(rng.uniform(0.06, 0.14))
            pan = float(rng.uniform(-0.7, 0.7))
            ang = (pan + 1.0) * 0.25 * math.pi
            out[pos : pos + d_len, 0] += drip * math.cos(ang)
            out[pos : pos + d_len, 1] += drip * math.sin(ang)
    elif detail == "forest_breeze":
        cnt = max(6, int(dur * 10 * density))
        leaves = granular_scatter(n, sr, grain_count=cnt, grain_ms=(12, 36), freq_range=(1800, 7600), cluster_decay=0.95, stereo=True, rng=rng)
        out += leaves * 0.08
    elif detail == "sand_whisper":
        cnt = max(4, int(dur * 10 * density))
        grains = granular_scatter(n, sr, grain_count=cnt, grain_ms=(8, 26), freq_range=(2400, 8800), cluster_decay=0.95, stereo=True, rng=rng)
        out += grains * 0.06
    elif detail in ("distant_rumble", "distant_traffic"):
        n_r = max(1, int(dur * 0.45 * density))
        for _ in range(n_r):
            pos = int(rng.uniform(0.05, 0.75) * n)
            r_len = min(n - pos, int(min(1.6, dur * 0.45) * sr))
            if r_len < 128:
                continue
            raw = butter_filter(colored_noise(r_len, "brown", rng), sr, "bandpass", 35.0, 180.0, 2)
            env = np.maximum(0.0, np.sin(math.pi * np.linspace(0.0, 1.0, r_len, dtype=np.float32))) ** 1.6
            amp = 0.16 if detail == "distant_rumble" else 0.09
            pan = float(rng.uniform(-0.6, 0.6))
            ang = (pan + 1.0) * 0.25 * math.pi
            out[pos : pos + r_len, 0] += raw * env * amp * math.cos(ang)
            out[pos : pos + r_len, 1] += raw * env * amp * math.sin(ang)
    elif detail == "hull_hum":
        t = np.arange(n, dtype=np.float32) / float(sr)
        hum = (0.5 * np.sin(2.0 * math.pi * 58.0 * t) + 0.35 * np.sin(2.0 * math.pi * 116.0 * t)) * 0.045
        out[:, 0] += hum
        out[:, 1] += hum
        ping = modal_resonator(min(n, int(0.4 * sr)), sr, base_hz=1240.0, material="steel", decay_s=0.14, brightness=0.65, rng=rng) * 0.025
        off = int(n * 0.35)
        end = min(n, off + len(ping))
        out[off:end, 0] += ping[: end - off]
        out[off:end, 1] += ping[: end - off] * 0.8
    elif detail == "surf_foam":
        t = np.arange(n, dtype=np.float32) / float(sr)
        wave_env = np.maximum(0.0, 0.5 + 0.5 * np.sin(2.0 * math.pi * 0.14 * t)) ** 2.2
        foam = butter_filter(colored_noise(n, "pink", rng), sr, "bandpass", 900.0, 5200.0, 2) * wave_env * 0.10
        out[:, 0] += foam
        out[:, 1] += np.roll(foam, int(0.004 * sr))

    return out


def synthesize_soundscape(
    kind: str,
    duration: float,
    sr: int = 48000,
    density: float = 1.0,
    brightness: float = 0.5,
    stereo_width: float = 1.0,
    seed: int = 2026,
) -> np.ndarray:
    """Synthesize a rich multi-layer stereo (N, 2) float32 soundscape bed."""
    resolved = resolve_soundscape_name(kind)
    spec = SOUNDSCAPE_PRESETS[resolved]
    n = max(64, int(round(max(0.05, float(duration)) * sr)))
    h = zlib.crc32(resolved.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.RandomState((int(seed) + h) & 0x7FFFFFFF)

    bed = _chunked_stereo_bed(n, spec, sr=sr, brightness=brightness, rng=rng)
    bed = _add_micro_detail_layer(bed, spec.get("micro_detail"), sr=sr, density=density, rng=rng)

    # Apply stereo width via Mid/Side scaling (ensures phase correlation stays cleanly positive!)
    w = float(np.clip(stereo_width, 0.0, 1.35))
    mid = 0.5 * (bed[:, 0] + bed[:, 1])
    side = 0.5 * (bed[:, 0] - bed[:, 1]) * w
    out = np.stack([mid + side, mid - side], axis=1).astype(np.float32)
    assert_finite_audio(out, context=f"soundscape '{resolved}'")
    return np.clip(out, -0.95, 0.95)


def generate_soundscape_spans(
    total_duration: float,
    spans: list[SoundscapeSpanSpec],
    sr: int = 48000,
) -> np.ndarray:
    """Synthesize and crossfade one or more timed multi-layer stereo SoundscapeSpanSpec segments."""
    n = max(64, int(round(max(0.05, float(total_duration)) * sr)))
    bus = np.zeros((n, 2), dtype=np.float32)
    for idx, sp in enumerate(spans):
        t0 = max(0.0, float(sp.start))
        t1 = min(total_duration, float(sp.end) if sp.end is not None else total_duration)
        if t1 <= t0 + 1e-3:
            continue
        i0 = int(round(t0 * sr))
        i1 = min(n, int(round(t1 * sr)))
        seg_n = i1 - i0
        if seg_n < 16:
            continue
        seg = synthesize_soundscape(
            kind=sp.kind,
            duration=seg_n / float(sr),
            sr=sr,
            density=sp.density,
            brightness=sp.brightness,
            stereo_width=sp.stereo_width,
            seed=int(sp.seed) + idx * 101,
        )
        seg = seg[:seg_n] * db_to_linear(sp.gain_db)
        env = np.ones(seg_n, dtype=np.float32)
        xf = min(seg_n // 3, int(round(max(0.02, sp.crossfade_s) * sr)))
        if xf > 1:
            env[:xf] = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            env[-xf:] = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        bus[i0:i1] += seg * env[:, None]
    assert_finite_audio(bus, context="soundscape spans bus")
    return np.clip(bus, -0.95, 0.95)
