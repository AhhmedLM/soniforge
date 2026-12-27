"""Broadcast and cinema loudness mastering presets (-16/-14/-23/-24 LUFS) with 2-pass linear FFmpeg loudnorm."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..core.audio_io import write_audio, write_wav_pcm24
from ..core.types import MasteringConfig, RenderError, ValidationError
from .dynamics import apply_true_peak_limiter

MASTERING_PRESETS: dict[str, dict[str, float]] = {
    "cinema_stream": {"target_lufs": -16.0, "true_peak_dbtp": -1.5, "lra": 11.0},
    "youtube_web": {"target_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 10.0},
    "broadcast_ebu": {"target_lufs": -23.0, "true_peak_dbtp": -1.0, "lra": 12.0},
    "cinema_theatrical": {"target_lufs": -24.0, "true_peak_dbtp": -2.0, "lra": 15.0},
}


def resolve_mastering_targets(cfg: MasteringConfig) -> tuple[float, float, float]:
    """Return (target_lufs, true_peak_dbtp, lra) from preset + explicit overrides."""
    key = cfg.preset.strip().lower()
    if key not in MASTERING_PRESETS:
        raise ValidationError(
            f"Unknown mastering preset '{cfg.preset}'. Available: {sorted(MASTERING_PRESETS)}"
        )
    spec = MASTERING_PRESETS[key]
    lufs = float(cfg.target_lufs if cfg.target_lufs is not None else spec["target_lufs"])
    tp = float(cfg.true_peak_dbtp if cfg.true_peak_dbtp is not None else spec["true_peak_dbtp"])
    lra = float(spec["lra"])
    return lufs, tp, lra


def _measure_loudnorm_stats(audio_path: Path, target_lufs: float, true_peak: float, lra: float) -> dict[str, float] | None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner",
        "-i", str(audio_path),
        "-af", f"loudnorm=I={target_lufs:.1f}:TP={true_peak:.1f}:LRA={lra:.1f}:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, flags=re.DOTALL)
    if not matches:
        return None
    try:
        stats = json.loads(matches[-1])
        vals = {
            "measured_I": float(stats["input_i"]),
            "measured_TP": float(stats["input_tp"]),
            "measured_LRA": float(stats["input_lra"]),
            "measured_thresh": float(stats["input_thresh"]),
            "offset": float(stats["target_offset"]),
        }
        if not all(math.isfinite(v) for v in vals.values()):
            return None
        if vals["measured_I"] < -65.0:
            return None
        return vals
    except Exception:
        return None


def build_loudnorm_filter(
    audio_path: Path | None,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.5,
    lra: float = 11.0,
    loudnorm_mode: str = "two_pass",
) -> str | None:
    """Build FFmpeg loudnorm filter string using 2-pass linear mastering when possible."""
    mode = loudnorm_mode.strip().lower()
    if mode == "off":
        return None
    base = f"loudnorm=I={target_lufs:.1f}:TP={true_peak_dbtp:.1f}:LRA={lra:.1f}"
    if mode == "two_pass" and audio_path is not None and audio_path.exists():
        st = _measure_loudnorm_stats(audio_path, target_lufs, true_peak_dbtp, lra)
        if st is not None:
            return (
                f"{base}:measured_I={st['measured_I']:.2f}:measured_LRA={st['measured_LRA']:.2f}:"
                f"measured_TP={st['measured_TP']:.2f}:measured_thresh={st['measured_thresh']:.2f}:"
                f"offset={st['offset']:.2f}:linear=true"
            )
    return base


def master_audio_file(
    samples: np.ndarray,
    sr: int,
    out_path: str | Path,
    mastering: MasteringConfig,
) -> Path:
    """
    Apply true-peak limiting, optional 2-pass linear FFmpeg loudnorm mastering,
    and encode to the target format (WAV 16/24/32f, FLAC, AAC, MP3, OGG).
    """
    target_lufs, true_peak_dbtp, lra = resolve_mastering_targets(mastering)
    limited = apply_true_peak_limiter(samples, sr=sr, ceiling_dbtp=true_peak_dbtp)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = out_p.suffix.lower().lstrip(".")
    fmt = (mastering.output_format or ext or "wav16").lower()
    if ext in ("flac", "aac", "m4a", "mp3", "ogg") and fmt == "wav16":
        fmt = ext

    if mastering.skip_loudnorm or mastering.loudnorm_mode.lower() == "off":
        return write_audio(out_p, limited, sr=sr, output_format=fmt, bitrate=mastering.bitrate)

    # Check if signal is effectively silent (avoid FFmpeg loudnorm boosting noise floor)
    if float(np.max(np.abs(limited))) < 1e-4:
        return write_audio(out_p, limited, sr=sr, output_format=fmt, bitrate=mastering.bitrate)

    nch = 1 if limited.ndim == 1 else int(limited.shape[1])
    with tempfile.TemporaryDirectory(prefix="soniforge_master_") as tmpdir:
        tmp_in = Path(tmpdir) / "pre_master.wav"
        write_wav_pcm24(tmp_in, limited, sr=sr)
        af = build_loudnorm_filter(
            tmp_in,
            target_lufs=target_lufs,
            true_peak_dbtp=true_peak_dbtp,
            lra=lra,
            loudnorm_mode=mastering.loudnorm_mode,
        )
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(tmp_in),
            "-ac", str(nch),
            "-ar", str(sr),
        ]
        if af:
            cmd.extend(["-af", af])
        if fmt in ("wav", "wav16"):
            cmd.extend(["-c:a", "pcm_s16le"])
        elif fmt == "wav24":
            cmd.extend(["-c:a", "pcm_s24le"])
        elif fmt == "wav32f":
            cmd.extend(["-c:a", "pcm_f32le"])
        elif fmt == "flac":
            cmd.extend(["-c:a", "flac"])
        elif fmt in ("aac", "m4a"):
            cmd.extend(["-c:a", "aac", "-b:a", str(mastering.bitrate)])
        elif fmt == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", str(mastering.bitrate)])
        elif fmt == "ogg":
            cmd.extend(["-c:a", "libvorbis", "-b:a", str(mastering.bitrate)])
        else:
            raise ValidationError(f"Unsupported output_format '{fmt}'")
        cmd.append(str(out_p))

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RenderError(f"FFmpeg mastering failed ({res.returncode}): {res.stderr.strip()}")
    return out_p
