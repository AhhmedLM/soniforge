"""Physical modeling & DSP synthesis primitives (Modal, Karplus-Strong, Granular, Biquads, FM, Saturation)."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt

# Physically inspired inharmonic modal frequency ratios for real materials
MATERIAL_MODES: dict[str, tuple[tuple[float, float, float], ...]] = {
    # (freq_ratio, relative_amp, decay_ratio)
    "wood": (
        (1.00, 1.00, 1.00),
        (1.58, 0.72, 0.78),
        (2.42, 0.55, 0.62),
        (3.19, 0.38, 0.45),
        (4.31, 0.25, 0.34),
        (5.68, 0.16, 0.25),
    ),
    "hollow_wood": (
        (1.00, 1.00, 1.00),
        (1.41, 0.85, 0.90),
        (2.08, 0.62, 0.72),
        (2.89, 0.44, 0.52),
        (3.95, 0.28, 0.38),
        (5.12, 0.18, 0.28),
    ),
    "steel": (
        (1.00, 1.00, 1.00),
        (1.59, 0.88, 0.94),
        (2.14, 0.76, 0.86),
        (2.76, 0.68, 0.78),
        (3.61, 0.55, 0.68),
        (4.53, 0.42, 0.58),
        (5.89, 0.30, 0.46),
        (7.42, 0.20, 0.36),
    ),
    "bronze": (
        (1.00, 1.00, 1.00),
        (1.48, 0.86, 0.92),
        (2.02, 0.74, 0.84),
        (2.67, 0.60, 0.75),
        (3.41, 0.45, 0.63),
        (4.29, 0.34, 0.52),
    ),
    "glass": (
        (1.00, 1.00, 1.00),
        (2.32, 0.82, 0.88),
        (3.86, 0.64, 0.74),
        (5.43, 0.48, 0.60),
        (7.19, 0.36, 0.48),
        (9.21, 0.24, 0.36),
    ),
    "stone": (
        (1.00, 1.00, 1.00),
        (1.37, 0.78, 0.74),
        (1.94, 0.62, 0.58),
        (2.68, 0.45, 0.44),
        (3.52, 0.32, 0.33),
        (4.71, 0.20, 0.24),
    ),
    "concrete": (
        (1.00, 1.00, 1.00),
        (1.43, 0.70, 0.65),
        (2.17, 0.50, 0.48),
        (3.11, 0.34, 0.35),
        (4.45, 0.22, 0.25),
    ),
    "membrane": (
        (1.00, 1.00, 1.00),
        (1.59, 0.75, 0.78),
        (2.14, 0.54, 0.60),
        (2.30, 0.48, 0.55),
        (2.92, 0.32, 0.42),
    ),
    "ceramic": (
        (1.00, 1.00, 1.00),
        (1.91, 0.78, 0.82),
        (3.04, 0.56, 0.66),
        (4.48, 0.38, 0.50),
        (6.15, 0.24, 0.38),
    ),
}


def colored_noise(n_samples: int, color: str = "white", rng: np.random.RandomState | None = None) -> np.ndarray:
    """Generate deterministic white, pink (-3dB/oct), brown (-6dB/oct), or sparse velvet noise."""
    n = max(1, int(n_samples))
    r = rng if rng is not None else np.random.RandomState(2026)
    c = color.strip().lower()
    if c == "white":
        return r.randn(n).astype(np.float32)
    if c == "velvet":
        out = np.zeros(n, dtype=np.float32)
        step = max(8, min(64, n // 32))
        n_pulses = max(1, n // step)
        offsets = r.randint(0, step, size=n_pulses)
        idx = np.minimum(n - 1, np.arange(n_pulses) * step + offsets)
        signs = r.choice([-1.0, 1.0], size=n_pulses).astype(np.float32)
        out[idx] = signs
        return out

    # Spectral shaping for pink / brown / blue noise
    white = r.randn(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0)
    freqs[0] = 1.0
    if c == "pink":
        scale = 1.0 / np.sqrt(freqs)
    elif c == "brown":
        scale = 1.0 / freqs
    elif c == "blue":
        scale = np.sqrt(freqs)
    else:
        scale = np.ones_like(freqs)
    scale[0] = 0.0
    sig = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    peak = float(np.percentile(np.abs(sig), 99.5)) if n > 16 else float(np.max(np.abs(sig)) + 1e-6)
    return (sig / max(peak, 1e-6)).astype(np.float32)


def _clamp_freq(hz: float, sr: int) -> float:
    nyq = 0.5 * float(sr)
    return float(max(12.0, min(nyq * 0.94, float(hz))))


def butter_filter(
    sig: np.ndarray,
    sr: int,
    kind: str = "bandpass",
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
    order: int = 4,
) -> np.ndarray:
    """Numerically stable second-order-section Butterworth filter (lowpass/highpass/bandpass/bandstop)."""
    arr = np.asarray(sig, dtype=np.float32)
    if arr.shape[0] < 8:
        return arr.copy()
    nyq = 0.5 * float(sr)
    k = kind.strip().lower()
    ord_n = max(1, min(6, int(order)))
    if k in ("lowpass", "lp", "lpf"):
        wn = _clamp_freq(high_hz if high_hz else low_hz, sr) / nyq
        sos = butter(ord_n, wn, btype="lowpass", output="sos")
    elif k in ("highpass", "hp", "hpf"):
        wn = _clamp_freq(low_hz, sr) / nyq
        sos = butter(ord_n, wn, btype="highpass", output="sos")
    elif k in ("bandpass", "bp", "bpf"):
        lo = _clamp_freq(low_hz, sr)
        hi = _clamp_freq(max(lo * 1.15 + 10.0, high_hz), sr)
        if hi <= lo + 2.0:
            hi = min(nyq * 0.95, lo * 1.25 + 20.0)
        sos = butter(ord_n, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    elif k in ("bandstop", "notch"):
        lo = _clamp_freq(low_hz, sr)
        hi = _clamp_freq(max(lo * 1.1 + 10.0, high_hz), sr)
        sos = butter(ord_n, [lo / nyq, hi / nyq], btype="bandstop", output="sos")
    else:
        return arr.copy()

    if arr.ndim == 1:
        return sosfilt(sos, arr).astype(np.float32)
    chans = [sosfilt(sos, arr[:, c]).astype(np.float32) for c in range(arr.shape[1])]
    return np.stack(chans, axis=1).astype(np.float32)


def biquad_peaking(sig: np.ndarray, sr: int, freq_hz: float, q: float = 1.4, gain_db: float = 0.0) -> np.ndarray:
    """Audio EQ Cookbook peaking biquad filter applied via sosfilt."""
    if abs(gain_db) < 0.05 or sig.shape[0] < 8:
        return np.asarray(sig, dtype=np.float32).copy()
    f0 = _clamp_freq(freq_hz, sr)
    w0 = 2.0 * math.pi * f0 / float(sr)
    alpha = math.sin(w0) / max(0.1, 2.0 * float(q))
    a_lin = 10.0 ** (float(gain_db) / 40.0)

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / a_lin

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    arr = np.asarray(sig, dtype=np.float32)
    if arr.ndim == 1:
        return sosfilt(sos, arr).astype(np.float32)
    return np.stack([sosfilt(sos, arr[:, c]).astype(np.float32) for c in range(arr.shape[1])], axis=1)


def biquad_shelf(
    sig: np.ndarray,
    sr: int,
    freq_hz: float,
    gain_db: float = 0.0,
    kind: str = "high_shelf",
    slope: float = 0.9,
) -> np.ndarray:
    """Audio EQ Cookbook low_shelf or high_shelf biquad filter."""
    if abs(gain_db) < 0.05 or sig.shape[0] < 8:
        return np.asarray(sig, dtype=np.float32).copy()
    f0 = _clamp_freq(freq_hz, sr)
    w0 = 2.0 * math.pi * f0 / float(sr)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    a_lin = 10.0 ** (float(gain_db) / 40.0)
    alpha = sin_w / 2.0 * math.sqrt(max(0.05, (a_lin + 1.0 / a_lin) * (1.0 / max(0.15, slope) - 1.0) + 2.0))
    sq = 2.0 * math.sqrt(a_lin) * alpha

    if kind == "low_shelf":
        b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w + sq)
        b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w)
        b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w - sq)
        a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w + sq
        a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w)
        a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w - sq
    else:
        b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w + sq)
        b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w)
        b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w - sq)
        a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w + sq
        a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w)
        a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w - sq

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    arr = np.asarray(sig, dtype=np.float32)
    if arr.ndim == 1:
        return sosfilt(sos, arr).astype(np.float32)
    return np.stack([sosfilt(sos, arr[:, c]).astype(np.float32) for c in range(arr.shape[1])], axis=1)


def soft_saturate(sig: np.ndarray, drive: float = 1.5, asymmetry: float = 0.0) -> np.ndarray:
    """Warm analog-style soft tanh saturation with optional even-harmonic asymmetry."""
    arr = np.asarray(sig, dtype=np.float32)
    d = max(0.05, float(drive))
    if d <= 1.01 and abs(asymmetry) < 1e-3:
        return arr.copy()
    x = arr * d + float(asymmetry) * (arr * arr)
    out = np.tanh(x) / math.tanh(max(1.0, d))
    # Remove tiny DC offset introduced by asymmetry
    if abs(asymmetry) > 1e-3 and out.shape[0] > 8:
        out = out - np.mean(out, axis=0, keepdims=True)
    return out.astype(np.float32)


def modal_resonator(
    n_samples: int,
    sr: int,
    base_hz: float = 240.0,
    material: str = "wood",
    decay_s: float = 0.18,
    brightness: float = 0.6,
    detune_spread: float = 0.015,
    rng: np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Synthesize a physically modeled multi-mode resonant body excited by an organic impulse burst.
    Combines inharmonic modal partials with frequency-dependent damping.
    """
    n = max(16, int(n_samples))
    r = rng if rng is not None else np.random.RandomState(2026)
    modes = MATERIAL_MODES.get(material, MATERIAL_MODES["wood"])
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)
    nyq = 0.47 * float(sr)

    for ratio, amp, d_ratio in modes:
        jitter = 1.0 + float(r.uniform(-detune_spread, detune_spread))
        freq = float(base_hz) * ratio * jitter
        if freq >= nyq or freq < 18.0:
            continue
        # High modes damp faster unless brightness is high
        bright_weight = (ratio ** (brightness - 0.85))
        tau = max(0.004, float(decay_s) * d_ratio * (0.65 + 0.55 * brightness))
        phase = float(r.uniform(0.0, 2.0 * math.pi))
        # Subtle initial pitch impact droop (2-4% drop over first 8ms like real struck solid)
        pitch_env = 1.0 + 0.03 * np.exp(-t / 0.006)
        inst_phase = 2.0 * math.pi * freq * np.cumsum(pitch_env) / float(sr) + phase
        out += (amp * bright_weight) * np.sin(inst_phase) * np.exp(-t / tau)

    # Short attack micro-ramp (0.6ms) to avoid harsh 1-sample DC click
    att = min(n // 4, max(4, int(round(0.0006 * sr))))
    out[:att] *= np.linspace(0.0, 1.0, att)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out /= peak
    return out.astype(np.float32)


def karplus_strong(
    n_samples: int,
    sr: int,
    freq_hz: float = 180.0,
    damping: float = 0.992,
    brightness: float = 0.6,
    excitation: str = "noise",
    rng: np.random.RandomState | None = None,
) -> np.ndarray:
    """Karplus-Strong physical waveguide (bowstrings, creaks, metallic chains, resonant cavities)."""
    n = max(32, int(n_samples))
    r = rng if rng is not None else np.random.RandomState(2026)
    period = max(4, min(n // 2, int(round(float(sr) / max(25.0, float(freq_hz))))))
    buf = colored_noise(period, color="pink" if excitation == "soft" else "white", rng=r).astype(np.float64)
    buf -= np.mean(buf)

    out = np.zeros(n, dtype=np.float64)
    out[:period] = buf
    g = float(np.clip(damping, 0.70, 0.9992))
    b = float(np.clip(brightness, 0.05, 0.95))
    # Fast block-recursive delay filter
    prev = 0.0
    for i in range(period, n):
        cur = out[i - period]
        # One-pole lowpass damping inside feedback loop
        filt = b * cur + (1.0 - b) * prev
        prev = filt
        out[i] = g * filt

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out /= peak
    return out.astype(np.float32)


def pitch_drop_body(
    n_samples: int,
    sr: int,
    start_hz: float = 190.0,
    end_hz: float = 38.0,
    sweep_ms: float = 55.0,
    decay_ms: float = 180.0,
    harmonic_2: float = 0.28,
    drive: float = 1.4,
) -> np.ndarray:
    """Physical impact sub/body thump with exponential pitch droop and warm 2nd harmonic."""
    n = max(16, int(n_samples))
    t = np.arange(n, dtype=np.float64) / float(sr)
    tau_p = max(0.002, float(sweep_ms) / 1000.0)
    tau_a = max(0.005, float(decay_ms) / 1000.0)
    freq_t = float(end_hz) + (float(start_hz) - float(end_hz)) * np.exp(-t / tau_p)
    phase = 2.0 * math.pi * np.cumsum(freq_t) / float(sr)
    sig = np.sin(phase) + float(harmonic_2) * np.sin(2.0 * phase + 0.35)
    env = np.exp(-t / tau_a)
    att = min(n // 4, max(4, int(round(0.0012 * sr))))
    env[:att] *= np.linspace(0.0, 1.0, att)
    out = soft_saturate((sig * env).astype(np.float32), drive=drive)
    peak = float(np.max(np.abs(out)))
    return (out / max(peak, 1e-6)).astype(np.float32)


def fm_inharmonic(
    n_samples: int,
    sr: int,
    carrier_hz: float = 420.0,
    mod_ratio: float = 2.73,
    mod_index_start: float = 5.0,
    mod_index_end: float = 0.4,
    decay_s: float = 0.45,
    pitch_bend_ratio: float = 1.0,
) -> np.ndarray:
    """Inharmonic FM bell/metal/blade/sci-fi resonator with decaying modulation index."""
    n = max(16, int(n_samples))
    t = np.arange(n, dtype=np.float64) / float(sr)
    dur = max(1e-4, n / float(sr))
    u = t / dur
    c_hz = float(carrier_hz) * (1.0 + (float(pitch_bend_ratio) - 1.0) * u)
    m_hz = c_hz * float(mod_ratio)
    idx = float(mod_index_end) + (float(mod_index_start) - float(mod_index_end)) * np.exp(-t / max(0.01, decay_s * 0.45))
    mod_phase = 2.0 * math.pi * np.cumsum(m_hz) / float(sr)
    car_phase = 2.0 * math.pi * np.cumsum(c_hz) / float(sr)
    sig = np.sin(car_phase + idx * np.sin(mod_phase)) * np.exp(-t / max(0.008, float(decay_s)))
    att = min(n // 4, max(4, int(round(0.0015 * sr))))
    sig[:att] *= np.linspace(0.0, 1.0, att)
    peak = float(np.max(np.abs(sig)))
    return (sig / max(peak, 1e-6)).astype(np.float32)


def granular_scatter(
    n_samples: int,
    sr: int,
    grain_count: int = 24,
    grain_ms: tuple[float, float] = (5.0, 22.0),
    freq_range: tuple[float, float] = (700.0, 6500.0),
    cluster_decay: float = 2.2,
    material: str | None = None,
    stereo: bool = True,
    rng: np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Generate realistic stochastic micro-grain textures (gravel crunch, glass shards, fire crackles,
    debris scatter, water droplets) with natural temporal clustering and stereo spread.
    """
    n = max(32, int(n_samples))
    r = rng if rng is not None else np.random.RandomState(2026)
    out = np.zeros((n, 2), dtype=np.float32) if stereo else np.zeros(n, dtype=np.float32)
    count = max(1, int(grain_count))

    for _ in range(count):
        # Cluster timing bias (higher cluster_decay front-loads grains near impact onset)
        u_pos = float(r.uniform(0.0, 1.0)) ** max(0.25, float(cluster_decay))
        start = int(u_pos * max(1, n - 16))
        g_dur_ms = float(r.uniform(grain_ms[0], grain_ms[1]))
        g_len = max(12, min(n - start, int(round(g_dur_ms * sr / 1000.0))))
        if g_len < 12:
            continue

        f_lo = float(r.uniform(freq_range[0], max(freq_range[0] + 50.0, freq_range[1] * 0.65)))
        f_hi = min(0.46 * sr, f_lo * float(r.uniform(1.4, 2.8)))
        if material:
            grain = modal_resonator(
                g_len, sr, base_hz=f_lo, material=material, decay_s=g_dur_ms / 1800.0, brightness=0.8, rng=r
            )
        else:
            raw_g = colored_noise(g_len, color="white", rng=r)
            grain = butter_filter(raw_g, sr, kind="bandpass", low_hz=f_lo, high_hz=f_hi, order=2)
            win = np.hanning(g_len).astype(np.float32) * np.exp(-np.linspace(0.0, 3.5, g_len, dtype=np.float32))
            grain = grain * win

        amp = float(r.uniform(0.25, 1.0)) * (1.0 - 0.55 * u_pos)
        g_peak = float(np.max(np.abs(grain)))
        if g_peak > 1e-6:
            grain = (grain / g_peak) * amp

        if stereo:
            pan = float(r.uniform(-0.75, 0.75))
            ang = (pan + 1.0) * 0.25 * math.pi
            out[start : start + g_len, 0] += grain * math.cos(ang)
            out[start : start + g_len, 1] += grain * math.sin(ang)
        else:
            out[start : start + g_len] += grain

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out /= peak
    return out.astype(np.float32)


def pitch_shift_clip(samples: np.ndarray, semitones: float) -> np.ndarray:
    """Smooth resampling pitch shift for mono or stereo clips (ideal for Foley micro-variation)."""
    arr = np.asarray(samples, dtype=np.float32)
    if abs(semitones) < 1e-3 or arr.shape[0] < 8:
        return arr.copy()
    factor = 2.0 ** (float(semitones) / 12.0)
    new_len = max(4, int(round(arr.shape[0] / factor)))
    x_old = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    if arr.ndim == 1:
        return np.interp(x_new, x_old, arr).astype(np.float32)
    chans = [np.interp(x_new, x_old, arr[:, c]).astype(np.float32) for c in range(arr.shape[1])]
    return np.stack(chans, axis=1).astype(np.float32)


def make_stereo_micro_width(mono: np.ndarray, sr: int, delay_ms: float = 0.8, diff_gain: float = 0.12, rng: np.random.RandomState | None = None) -> np.ndarray:
    """Convert mono physical source to natural stereo with subtle micro-decorrelation."""
    m = np.asarray(mono, dtype=np.float32)
    n = len(m)
    out = np.zeros((n, 2), dtype=np.float32)
    out[:, 0] = m
    shift = max(0, min(n - 1, int(round(max(0.0, delay_ms) * sr / 1000.0))))
    if shift > 0:
        out[shift:, 1] = m[: n - shift]
        out[:shift, 1] = m[:shift] * 0.5
    else:
        out[:, 1] = m
    if diff_gain > 1e-4 and n > 32:
        r = rng if rng is not None else np.random.RandomState(1337)
        side = butter_filter(colored_noise(n, "pink", rng=r), sr, "bandpass", 400.0, 4500.0, order=2)
        env = np.abs(m)
        w = max(8, int(0.008 * sr))
        env_smooth = np.convolve(env, np.ones(w, dtype=np.float32) / w, mode="same")
        side_sig = side * env_smooth * float(diff_gain)
        out[:, 0] += side_sig
        out[:, 1] -= side_sig
    return out.astype(np.float32)


def normalize_peak(samples: np.ndarray, target_dbfs: float = -1.5) -> np.ndarray:
    """Normalize mono or stereo array peak cleanly to target_dbfs."""
    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak <= 1e-7:
        return arr.copy()
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    return (arr * (target_lin / peak)).astype(np.float32)
