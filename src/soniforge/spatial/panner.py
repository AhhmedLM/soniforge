"""3D-to-Stereo spatializer: equal-power panning, ITD Haas micro-delay, distance air-absorption, and Doppler."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, ensure_stereo
from ..core.envelopes import KeyframeTrack
from ..synth.primitives import butter_filter, pitch_shift_clip

SPEED_OF_SOUND_MPS = 343.0


def apply_distance_attenuation(samples: np.ndarray, sr: int, distance_m: float = 1.5, ref_distance_m: float = 1.5) -> np.ndarray:
    """Apply physical inverse-distance rolloff and atmospheric high-frequency air absorption."""
    d = max(0.35, float(distance_m))
    ref = max(0.35, float(ref_distance_m))
    if abs(d - ref) < 0.05:
        return np.asarray(samples, dtype=np.float32).copy()

    # Smooth inverse distance gain (capped gently for close proximity)
    gain = float(np.clip(ref / max(ref * 0.6, d), 0.10, 1.35))
    out = np.asarray(samples, dtype=np.float32) * gain

    # Atmospheric HF absorption starts noticeably beyond 2.5m
    if d > 2.5:
        cutoff = float(np.clip(16500.0 * math.exp(-0.075 * (d - 2.5)), 1400.0, 16500.0))
        out = butter_filter(out, sr, kind="lowpass", high_hz=cutoff, order=2)
    return out.astype(np.float32)


def apply_doppler(samples: np.ndarray, doppler_mps: float = 0.0) -> np.ndarray:
    """Apply physical Doppler pitch shift for approaching (+mps) or receding (-mps) sources."""
    v = float(np.clip(doppler_mps, -120.0, 120.0))
    if abs(v) < 0.5:
        return np.asarray(samples, dtype=np.float32).copy()
    ratio = SPEED_OF_SOUND_MPS / max(60.0, SPEED_OF_SOUND_MPS - v)
    semitones = 12.0 * math.log2(ratio)
    return pitch_shift_clip(samples, semitones)


def spatialize_stereo(
    samples: np.ndarray,
    sr: int,
    pan: float = 0.0,
    distance_m: float = 1.5,
    doppler_mps: float = 0.0,
    keyframes: dict[str, list[dict[str, Any]]] | None = None,
) -> np.ndarray:
    """
    Spatialize mono or stereo audio into stereo (N, 2) with:
      - Physical distance attenuation + HF air absorption
      - Optional Doppler velocity shift
      - Equal-power stereo panning (static or keyframed)
      - Subtle physically accurate ITD interaural micro-delay (<= 0.60 ms)
    """
    sig = ensure_stereo(samples)
    if abs(doppler_mps) >= 0.5:
        sig = apply_doppler(sig, doppler_mps)
    sig = apply_distance_attenuation(sig, sr=sr, distance_m=distance_m)

    n = sig.shape[0]
    if n < 4:
        return sig

    kf = keyframes or {}
    if "distance_m" in kf and kf["distance_m"]:
        t_arr = np.arange(n, dtype=np.float64) / float(sr)
        d_curve = KeyframeTrack(kf["distance_m"]).evaluate_array(t_arr)
        d_gain = np.clip(1.5 / np.maximum(0.8, d_curve), 0.12, 1.35).astype(np.float32)
        sig = sig * d_gain[:, None]

    if "pan" in kf and kf["pan"]:
        t_arr = np.arange(n, dtype=np.float64) / float(sr)
        p_curve = np.clip(KeyframeTrack(kf["pan"]).evaluate_array(t_arr), -1.0, 1.0)
        ang = (p_curve + 1.0) * (0.25 * math.pi)
        mono = sig.mean(axis=1)
        out = np.stack([mono * np.cos(ang), mono * np.sin(ang)], axis=1).astype(np.float32)
    else:
        p = float(np.clip(pan, -1.0, 1.0))
        if abs(p) > 1e-3:
            ang = (p + 1.0) * 0.25 * math.pi
            # Preserve subtle stereo width of source while steering image cleanly
            l_w = math.cos(ang) * math.sqrt(2.0)
            r_w = math.sin(ang) * math.sqrt(2.0)
            out = np.stack([sig[:, 0] * l_w, sig[:, 1] * r_w], axis=1).astype(np.float32)
            # ITD Haas micro-delay (up to 0.55 ms on far ear for realistic 3D ear localization)
            itd_s = int(round(abs(p) * 0.00055 * sr))
            if itd_s > 0 and itd_s < n - 1:
                if p > 0:  # source on right -> delay left channel slightly
                    out[itd_s:, 0] = out[: n - itd_s, 0]
                    out[:itd_s, 0] = 0.0
                else:  # source on left -> delay right channel slightly
                    out[itd_s:, 1] = out[: n - itd_s, 1]
                    out[:itd_s, 1] = 0.0
        else:
            out = sig

    assert_finite_audio(out, context="spatialize_stereo")
    return out.astype(np.float32)
