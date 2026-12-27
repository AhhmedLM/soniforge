"""Quantitative audio QA metrics: True-Peak, LUFS, dynamic jumps, stereo phase correlation, and spectral balance."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import sosfilt

from ..core.audio_io import linear_to_db
from ..core.types import AudioQAReport
from ..mix.dynamics import estimate_true_peak_dbtp


def _k_weighting_sos(sr: int) -> np.ndarray:
    """Approximate ITU-R BS.1770 K-weighting cascade (pre-shelf + RLB highpass) for accurate LUFS measurement."""
    # Stage 1: +4 dB high-shelf around 1681 Hz; Stage 2: 2nd-order HPF around 38 Hz
    w1 = 2.0 * math.pi * min(1681.97, sr * 0.42) / float(sr)
    a1 = 10.0 ** (4.0 / 40.0)
    cos1 = math.cos(w1)
    sin1 = math.sin(w1)
    alpha1 = sin1 / 2.0 * math.sqrt((a1 + 1.0 / a1) * (1.0 / 0.7071 - 1.0) + 2.0)
    sq1 = 2.0 * math.sqrt(a1) * alpha1
    b0 = a1 * ((a1 + 1.0) + (a1 - 1.0) * cos1 + sq1)
    b1 = -2.0 * a1 * ((a1 - 1.0) + (a1 + 1.0) * cos1)
    b2 = a1 * ((a1 + 1.0) + (a1 - 1.0) * cos1 - sq1)
    a0 = (a1 + 1.0) - (a1 - 1.0) * cos1 + sq1
    aa1 = 2.0 * ((a1 - 1.0) - (a1 + 1.0) * cos1)
    aa2 = (a1 + 1.0) - (a1 - 1.0) * cos1 - sq1
    s1 = [b0 / a0, b1 / a0, b2 / a0, 1.0, aa1 / a0, aa2 / a0]

    w2 = 2.0 * math.pi * min(38.135, sr * 0.1) / float(sr)
    cos2 = math.cos(w2)
    sin2 = math.sin(w2)
    alpha2 = sin2 / (2.0 * 0.5003)
    hb0 = (1.0 + cos2) / 2.0
    hb1 = -(1.0 + cos2)
    hb2 = (1.0 + cos2) / 2.0
    ha0 = 1.0 + alpha2
    ha1 = -2.0 * cos2
    ha2 = 1.0 - alpha2
    s2 = [hb0 / ha0, hb1 / ha0, hb2 / ha0, 1.0, ha1 / ha0, ha2 / ha0]
    return np.array([s1, s2], dtype=np.float64)


def _apply_k_weight(arr: np.ndarray, sr: int) -> np.ndarray:
    sos = _k_weighting_sos(sr)
    if arr.ndim == 1:
        return sosfilt(sos, arr.astype(np.float64))
    return np.stack([sosfilt(sos, arr[:, c].astype(np.float64)) for c in range(arr.shape[1])], axis=1)


def measure_integrated_lufs(samples: np.ndarray, sr: int = 48000) -> float:
    """Measure ITU-R BS.1770 gated integrated loudness in LUFS."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return -120.0
    kw = _apply_k_weight(arr, sr)
    block = max(64, int(round(0.400 * sr)))
    hop = max(32, int(round(0.100 * sr)))
    n = kw.shape[0]
    if n < block:
        ms = float(np.mean(kw * kw)) if kw.ndim == 1 else float(np.sum(np.mean(kw * kw, axis=0)))
        return -120.0 if ms <= 1e-12 else float(-0.691 + 10.0 * math.log10(ms))

    powers: list[float] = []
    for pos in range(0, n - block + 1, hop):
        seg = kw[pos : pos + block]
        ms = float(np.mean(seg * seg)) if seg.ndim == 1 else float(np.sum(np.mean(seg * seg, axis=0)))
        if ms > 1e-12:
            powers.append(ms)
    if not powers:
        return -120.0
    p_arr = np.array(powers, dtype=np.float64)
    lufs_blocks = -0.691 + 10.0 * np.log10(p_arr)
    # Absolute gate at -70 LUFS
    abs_mask = lufs_blocks > -70.0
    if not np.any(abs_mask):
        return -120.0
    ungated = -0.691 + 10.0 * math.log10(float(np.mean(p_arr[abs_mask])))
    # Relative gate at ungated - 10 LU
    rel_mask = abs_mask & (lufs_blocks > (ungated - 10.0))
    if not np.any(rel_mask):
        return float(ungated)
    return float(-0.691 + 10.0 * math.log10(float(np.mean(p_arr[rel_mask]))))


def compute_short_term_lufs(samples: np.ndarray, sr: int = 48000, window_s: float = 0.4, hop_s: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Compute (times_s, lufs_values) curve for plotting on the visual QA sheet."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.array([0.0], dtype=np.float32), np.array([-80.0], dtype=np.float32)
    kw = _apply_k_weight(arr, sr)
    n = kw.shape[0]
    win = max(64, min(n, int(round(window_s * sr))))
    hop = max(32, int(round(hop_s * sr)))
    times: list[float] = []
    vals: list[float] = []
    for pos in range(0, max(1, n - win + 1), hop):
        seg = kw[pos : pos + win]
        ms = float(np.mean(seg * seg)) if seg.ndim == 1 else float(np.sum(np.mean(seg * seg, axis=0)))
        lufs = -80.0 if ms <= 1e-10 else max(-80.0, float(-0.691 + 10.0 * math.log10(ms)))
        times.append((pos + 0.5 * win) / float(sr))
        vals.append(lufs)
    if not times:
        times = [0.0]
        vals = [-80.0]
    return np.array(times, dtype=np.float32), np.array(vals, dtype=np.float32)


def compute_spectral_balance(samples: np.ndarray, sr: int = 48000) -> dict[str, float]:
    """Measure energy distribution (%) across 6 studio spectral bands to detect mud/harshness/thinness."""
    arr = np.asarray(samples, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    if mono.size < 64 or not np.all(np.isfinite(mono)):
        return {"sub_pct": 0.0, "bass_pct": 0.0, "low_mid_mud_pct": 0.0, "mid_pct": 0.0, "presence_pct": 0.0, "air_pct": 0.0}

    # Welch-style averaged PSD over 2048-sample windows
    nfft = min(2048, len(mono))
    hop = max(64, nfft // 2)
    win = np.hanning(nfft).astype(np.float32)
    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    count = 0
    for pos in range(0, max(1, len(mono) - nfft + 1), hop):
        seg = mono[pos : pos + nfft]
        if len(seg) < nfft:
            pad = np.zeros(nfft, dtype=np.float32)
            pad[: len(seg)] = seg
            seg = pad
        spec = np.fft.rfft(seg * win)
        psd += (spec.real ** 2 + spec.imag ** 2)
        count += 1
    psd /= max(1, count)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    total = float(np.sum(psd[(freqs >= 20.0) & (freqs <= min(18000.0, sr * 0.48))]))
    if total <= 1e-12:
        return {"sub_pct": 0.0, "bass_pct": 0.0, "low_mid_mud_pct": 0.0, "mid_pct": 0.0, "presence_pct": 0.0, "air_pct": 0.0}

    def _band_pct(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return round(100.0 * float(np.sum(psd[m])) / total, 1)

    return {
        "sub_pct": _band_pct(20.0, 80.0),
        "bass_pct": _band_pct(80.0, 200.0),
        "low_mid_mud_pct": _band_pct(200.0, 500.0),
        "mid_pct": _band_pct(500.0, 2000.0),
        "presence_pct": _band_pct(2000.0, 6000.0),
        "air_pct": _band_pct(6000.0, min(18000.0, sr * 0.48)),
    }


def analyze_audio_array(
    samples: np.ndarray,
    sr: int = 48000,
    audio_path: str = "",
    qa_sheet_path: str | None = None,
    target_lufs: float | None = None,
    max_true_peak_dbtp: float = -0.9,
    jump_warn_db: float = 22.0,
) -> AudioQAReport:
    """Run complete broadcast, cinematic, phase, and spectral QA analysis on a float32 audio array."""
    arr = np.asarray(samples, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    n = int(arr.shape[0])
    dur = n / float(max(1, sr))
    has_bad = bool(arr.size > 0 and not np.all(np.isfinite(arr)))

    if has_bad:
        return AudioQAReport(
            audio_path=str(audio_path),
            qa_sheet_path=qa_sheet_path,
            status="fail",
            sample_rate=int(sr),
            channels=channels,
            duration_s=round(dur, 3),
            peak_dbfs=0.0,
            true_peak_dbtp=0.0,
            rms_dbfs=-120.0,
            integrated_lufs=-120.0,
            crest_db=0.0,
            max_dynamic_jump_db=0.0,
            clipped_samples=0,
            phase_correlation=0.0,
            silence_ratio=0.0,
            is_silent=False,
            has_nan_or_inf=True,
            warnings=[],
            errors=["Non-finite (NaN/Inf) audio samples detected"],
        )

    env = np.max(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)
    if n == 0:
        return AudioQAReport(
            audio_path=str(audio_path),
            qa_sheet_path=qa_sheet_path,
            status="fail",
            sample_rate=int(sr),
            channels=channels,
            duration_s=0.0,
            peak_dbfs=-120.0,
            true_peak_dbtp=-120.0,
            rms_dbfs=-120.0,
            integrated_lufs=-120.0,
            crest_db=0.0,
            max_dynamic_jump_db=0.0,
            clipped_samples=0,
            phase_correlation=1.0,
            silence_ratio=1.0,
            is_silent=True,
            has_nan_or_inf=False,
            warnings=[],
            errors=["Audio stream is empty"],
        )

    peak = float(np.max(env))
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak_dbfs = linear_to_db(peak)
    rms_dbfs = linear_to_db(rms)
    true_peak_dbtp = estimate_true_peak_dbtp(arr)
    lufs = measure_integrated_lufs(arr, sr=sr)
    crest_db = max(0.0, peak_dbfs - rms_dbfs)
    clipped = int(np.sum(env >= 0.995))
    is_silent = peak < 1e-4

    # Silence ratio across 50ms blocks
    win = max(64, int(round(0.05 * sr)))
    n_win = n // win
    max_jump = 0.0
    silent_blocks = 0
    if n_win >= 1:
        blocks = env[: n_win * win].reshape(n_win, win)
        blk_rms = np.sqrt(np.mean(blocks * blocks, axis=1))
        blk_db = 20.0 * np.log10(np.maximum(blk_rms, 1e-6))
        silent_blocks = int(np.sum(blk_db < -62.0))
        for i in range(1, n_win):
            if blk_db[i - 1] > -58.0 and blk_db[i] > -18.0:
                jump = float(blk_db[i] - blk_db[i - 1])
                if jump > max_jump:
                    max_jump = jump
    silence_ratio = float(silent_blocks) / float(max(1, n_win))

    # Stereo L/R phase correlation in [-1, +1]
    if arr.ndim == 2 and arr.shape[1] >= 2:
        l_ch = arr[:, 0].astype(np.float64)
        r_ch = arr[:, 1].astype(np.float64)
        denom = math.sqrt(float(np.sum(l_ch * l_ch) * np.sum(r_ch * r_ch)))
        phase_corr = float(np.sum(l_ch * r_ch) / denom) if denom > 1e-12 else 1.0
    else:
        phase_corr = 1.0

    spectral = compute_spectral_balance(arr, sr=sr)

    errors: list[str] = []
    warnings: list[str] = []
    if is_silent:
        errors.append("Audio stream is completely silent (peak < -80 dBFS)")
    if clipped > 16:
        errors.append(f"Digital clipping detected ({clipped} samples >= -0.04 dBFS)")
    if true_peak_dbtp > max_true_peak_dbtp:
        warnings.append(
            f"True Peak ({true_peak_dbtp:.2f} dBTP) exceeds broadcast ceiling ({max_true_peak_dbtp:.1f} dBTP)"
        )
    if phase_corr < 0.0:
        errors.append(
            f"Negative stereo phase correlation ({phase_corr:.2f}) — audio will cancel out on mono playback!"
        )
    elif phase_corr < 0.20:
        warnings.append(
            f"Low stereo phase correlation ({phase_corr:.2f}) — verify stereo widening won't thin out in mono"
        )
    if max_jump > float(jump_warn_db):
        warnings.append(
            f"Sudden dynamic jump of +{max_jump:.1f} dB exceeds {jump_warn_db:.1f} dB threshold"
        )
    if not is_silent and spectral.get("low_mid_mud_pct", 0.0) > 68.0:
        warnings.append(
            f"Excessive low-mid spectral mud ({spectral['low_mid_mud_pct']:.1f}% energy in 200-500 Hz)"
        )
    if target_lufs is not None and not is_silent and lufs > -65.0:
        if abs(lufs - float(target_lufs)) > 3.5:
            warnings.append(
                f"Integrated loudness ({lufs:.1f} LUFS) deviates >3.5 LU from target ({target_lufs:.1f} LUFS)"
            )

    status = "fail" if errors else ("warn" if warnings else "pass")
    return AudioQAReport(
        audio_path=str(audio_path),
        qa_sheet_path=qa_sheet_path,
        status=status,
        sample_rate=int(sr),
        channels=channels,
        duration_s=round(dur, 3),
        peak_dbfs=round(peak_dbfs, 2),
        true_peak_dbtp=round(true_peak_dbtp, 2),
        rms_dbfs=round(rms_dbfs, 2),
        integrated_lufs=round(lufs, 2),
        crest_db=round(crest_db, 2),
        max_dynamic_jump_db=round(max_jump, 2),
        clipped_samples=clipped,
        phase_correlation=round(phase_corr, 3),
        silence_ratio=round(silence_ratio, 3),
        is_silent=is_silent,
        has_nan_or_inf=False,
        spectral_balance=spectral,
        warnings=warnings,
        errors=errors,
    )
