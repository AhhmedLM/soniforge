"""Soft-knee compression, lookahead true-peak limiting, and smooth sidechain ducking."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

from ..core.audio_io import assert_finite_audio, db_to_linear


def apply_soft_knee_compressor(
    samples: np.ndarray,
    sr: int = 48000,
    threshold_db: float = -12.0,
    ratio: float = 2.5,
    knee_db: float = 6.0,
    attack_ms: float = 8.0,
    release_ms: float = 95.0,
    makeup_db: float = 0.0,
) -> np.ndarray:
    """Gentle musical soft-knee dynamic range compressor preserving dramatic transients."""
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context="soft_knee_compressor input")
    if arr.size == 0 or ratio <= 1.01:
        return arr.copy()

    is_stereo = arr.ndim == 2
    detector = np.max(np.abs(arr), axis=1) if is_stereo else np.abs(arr)

    hop = max(1, int(round(0.002 * sr)))
    n = len(detector)
    n_blocks = max(1, (n + hop - 1) // hop)
    padded = np.zeros(n_blocks * hop, dtype=np.float32)
    padded[:n] = detector
    blk_peak = np.max(padded.reshape(n_blocks, hop), axis=1)

    hop_s = hop / float(sr)
    att_a = math.exp(-hop_s / max(1e-4, attack_ms / 1000.0))
    rel_a = math.exp(-hop_s / max(1e-4, release_ms / 1000.0))
    env_blk = np.zeros(n_blocks, dtype=np.float32)
    cur = 0.0
    for i in range(n_blocks):
        x = float(blk_peak[i])
        if x > cur:
            cur = att_a * cur + (1.0 - att_a) * x
        else:
            cur = rel_a * cur + (1.0 - rel_a) * x
        env_blk[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env_blk, 1e-6))
    t_db = float(threshold_db)
    w_db = max(0.1, float(knee_db))
    r = max(1.0, float(ratio))

    over = env_db - t_db
    gain_red_db = np.zeros_like(env_db)
    in_knee = (over > -0.5 * w_db) & (over < 0.5 * w_db)
    above_knee = over >= 0.5 * w_db

    gain_red_db[in_knee] = (1.0 / r - 1.0) * ((over[in_knee] + 0.5 * w_db) ** 2) / (2.0 * w_db)
    gain_red_db[above_knee] = (1.0 / r - 1.0) * over[above_knee]

    gain_blk = np.power(10.0, (gain_red_db + float(makeup_db)) / 20.0).astype(np.float32)
    xs_blk = (np.arange(n_blocks, dtype=np.float32) + 0.5) * hop
    xs_full = np.arange(n, dtype=np.float32)
    gain_full = np.interp(xs_full, xs_blk, gain_blk).astype(np.float32)

    out = arr * gain_full[:, None] if is_stereo else arr * gain_full
    assert_finite_audio(out, context="soft_knee_compressor output")
    return out.astype(np.float32)


def apply_sidechain_ducking(
    target_bus: np.ndarray,
    key_bus: np.ndarray,
    sr: int = 48000,
    duck_db: float = -5.5,
    threshold: float = 0.035,
    window_s: float = 0.12,
) -> np.ndarray:
    """Smoothly duck target_bus whenever key_bus (e.g. dialogue) RMS envelope is active."""
    if duck_db >= -0.05 or target_bus.size == 0 or key_bus.size == 0:
        return np.asarray(target_bus, dtype=np.float32).copy()
    key_mono = np.max(np.abs(key_bus), axis=1) if key_bus.ndim == 2 else np.abs(key_bus)
    if float(np.max(key_mono)) <= 1e-4:
        return np.asarray(target_bus, dtype=np.float32).copy()

    n = min(target_bus.shape[0], key_mono.shape[0])
    win = max(1, int(round(window_s * sr)))
    env = np.convolve(key_mono[:n], np.ones(win, dtype=np.float32) / win, mode="same")
    active = np.clip(env / max(1e-4, float(threshold)), 0.0, 1.0)
    duck_lin = db_to_linear(float(duck_db))
    curve = (1.0 - active * (1.0 - duck_lin)).astype(np.float32)

    out = np.asarray(target_bus, dtype=np.float32).copy()
    if out.ndim == 2:
        out[:n] *= curve[:, None]
    else:
        out[:n] *= curve
    return out


def estimate_true_peak_dbtp(samples: np.ndarray) -> float:
    """Estimate inter-sample true peak in dBTP using 4x polyphase oversampling."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    if arr.shape[0] < 16:
        peak = float(np.max(np.abs(arr)))
    elif arr.ndim == 1:
        up = resample_poly(arr, 4, 1)
        peak = float(np.max(np.abs(up)))
    else:
        peaks = [float(np.max(np.abs(resample_poly(arr[:, c], 4, 1)))) for c in range(arr.shape[1])]
        peak = max(peaks)
    if peak <= 1e-9:
        return -120.0
    return float(20.0 * math.log10(peak))


def apply_true_peak_limiter(
    samples: np.ndarray,
    sr: int = 48000,
    ceiling_dbtp: float = -1.5,
    release_ms: float = 55.0,
) -> np.ndarray:
    """Clean lookahead true-peak ceiling limiter preventing clipping & inter-sample overs."""
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context="true_peak_limiter input")
    if arr.size == 0:
        return arr.copy()

    ceiling = db_to_linear(float(ceiling_dbtp))
    # First smooth envelope limiting on sample peaks
    det = np.max(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)
    if float(np.max(det)) > ceiling:
        hop = max(1, int(round(0.001 * sr)))
        n = len(det)
        n_blk = max(1, (n + hop - 1) // hop)
        pad = np.zeros(n_blk * hop, dtype=np.float32)
        pad[:n] = det
        blk_max = np.max(pad.reshape(n_blk, hop), axis=1)
        # 2ms lookahead via max over [i, i+2]
        la = np.maximum(blk_max, np.roll(blk_max, -1))
        la[-1] = blk_max[-1]
        desired = np.minimum(1.0, ceiling / np.maximum(la, 1e-6))

        rel_a = math.exp(-(hop / float(sr)) / max(0.005, release_ms / 1000.0))
        gain_blk = np.ones(n_blk, dtype=np.float32)
        cur = 1.0
        for i in range(n_blk):
            d_g = float(desired[i])
            if d_g < cur:
                cur = d_g  # instant attack to prevent overshoot
            else:
                cur = rel_a * cur + (1.0 - rel_a) * d_g
            gain_blk[i] = cur
        xs_blk = (np.arange(n_blk, dtype=np.float32) + 0.5) * hop
        gain_full = np.interp(np.arange(n, dtype=np.float32), xs_blk, gain_blk).astype(np.float32)
        arr = arr * (gain_full[:, None] if arr.ndim == 2 else gain_full)

    # Final true-peak verification pass (catches any tiny inter-sample overshoot)
    tp_db = estimate_true_peak_dbtp(arr)
    if tp_db > float(ceiling_dbtp) + 0.05:
        scale = db_to_linear(float(ceiling_dbtp) - tp_db)
        arr = arr * scale

    assert_finite_audio(arr, context="true_peak_limiter output")
    return arr.astype(np.float32)
