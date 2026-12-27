"""Safe audio I/O (WAV PCM16/PCM24/Float32, FFmpeg decoding/encoding, resampling, NaN guards)."""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .types import AssetError, RenderError, ValidationError


def assert_finite_audio(samples: np.ndarray, context: str = "audio") -> None:
    """Raise ValidationError immediately if any NaN or Inf exists in an audio array."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return
    if not np.all(np.isfinite(arr)):
        n_nan = int(np.sum(np.isnan(arr)))
        n_inf = int(np.sum(np.isinf(arr)))
        raise ValidationError(
            f"Non-finite audio samples detected in {context} (NaN={n_nan}, Inf={n_inf})"
        )


def db_to_linear(db: float) -> float:
    """Convert decibels to linear amplitude multiplier."""
    return float(10.0 ** (float(db) / 20.0))


def linear_to_db(val: float, floor_db: float = -120.0) -> float:
    """Convert linear amplitude to decibels with safe floor."""
    v = abs(float(val))
    if v <= 1e-12:
        return float(floor_db)
    return max(float(floor_db), float(20.0 * math.log10(v)))


def ensure_stereo(samples: np.ndarray) -> np.ndarray:
    """Normalize mono (N,) or (N, 1) array into stereo (N, 2) float32 array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1).astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return np.repeat(arr, 2, axis=1).astype(np.float32)
        if arr.shape[1] == 2:
            return arr.astype(np.float32)
        # Downmix >2 channels safely to stereo
        left = arr[:, 0::2].mean(axis=1)
        right = arr[:, 1::2].mean(axis=1)
        return np.stack([left, right], axis=1).astype(np.float32)
    raise ValidationError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def ensure_channels(samples: np.ndarray, channels: int) -> np.ndarray:
    """Convert audio array cleanly to 1 (shape (N,)) or 2 (shape (N, 2)) channels."""
    arr = np.asarray(samples, dtype=np.float32)
    if channels == 2:
        return ensure_stereo(arr)
    if channels == 1:
        if arr.ndim == 1:
            return arr.astype(np.float32)
        if arr.ndim == 2:
            return arr.mean(axis=1).astype(np.float32)
        raise ValidationError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    raise ValidationError(f"channels must be 1 or 2, got {channels}")


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase-resample mono (N,) or stereo (N, 2) float32 audio cleanly."""
    arr = np.asarray(samples, dtype=np.float32)
    if int(orig_sr) == int(target_sr) or arr.shape[0] == 0:
        return arr.copy()
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    if arr.ndim == 1:
        out = resample_poly(arr, up, down).astype(np.float32)
    else:
        chans = [resample_poly(arr[:, c], up, down).astype(np.float32) for c in range(arr.shape[1])]
        out = np.stack(chans, axis=1).astype(np.float32)
    assert_finite_audio(out, context="resampled audio")
    return out


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        # 24-bit signed little-endian PCM
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AssetError(f"Unsupported WAV sample width {sw} bytes in {path}")

    if nch > 1:
        arr = arr.reshape(-1, nch)
    return arr.astype(np.float32), int(sr)


def _decode_via_ffmpeg(path: Path, target_sr: int, channels: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(path),
        "-vn",
        "-ac", str(channels),
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise AssetError(f"FFmpeg failed decoding audio '{path}': {err}")
    n_bytes = len(res.stdout) - (len(res.stdout) % (4 * channels))
    if n_bytes == 0:
        return np.zeros((0, 2), dtype=np.float32) if channels == 2 else np.zeros((0,), dtype=np.float32)
    arr = np.frombuffer(res.stdout[:n_bytes], dtype=np.float32).copy()
    if channels == 2:
        arr = arr.reshape(-1, 2)
    assert_finite_audio(arr, context=str(path))
    return arr


def load_audio(
    path: str | Path,
    target_sr: int = 48000,
    channels: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Load any WAV/FLAC/MP3/AAC/OGG/MP4 audio file into float32 [-1, 1] at target_sr.
    Fast native path for PCM WAV; automatic FFmpeg fallback for float WAV / compressed / video files.
    """
    p = Path(path)
    if not p.exists():
        raise AssetError(f"Audio file not found: {p}")

    arr: np.ndarray
    sr: int
    if p.suffix.lower() == ".wav":
        try:
            arr, sr = _read_wav_pcm(p)
            if sr != target_sr and arr.shape[0] > 0:
                arr = resample_audio(arr, sr, target_sr)
                sr = target_sr
            if channels is not None:
                arr = ensure_channels(arr, channels)
            assert_finite_audio(arr, context=str(p))
            return arr, sr
        except (wave.Error, AssetError):
            pass

    ch_req = int(channels) if channels is not None else 2
    arr = _decode_via_ffmpeg(p, target_sr=target_sr, channels=ch_req)
    return arr, int(target_sr)


def write_wav_pcm16(path: str | Path, samples: np.ndarray, sr: int = 48000) -> Path:
    """Write float32 mono (N,) or stereo (N, 2) array in [-1, 1] to 16-bit PCM WAV."""
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context=str(path))
    if arr.ndim == 1:
        nch = 1
        flat = arr
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        nch = int(arr.shape[1])
        flat = arr.reshape(-1)
    else:
        raise ValidationError(f"write_wav_pcm16 expects shape (N,) or (N, 2), got {arr.shape}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(flat * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return p


def write_wav_pcm24(path: str | Path, samples: np.ndarray, sr: int = 48000) -> Path:
    """Write float32 mono (N,) or stereo (N, 2) array in [-1, 1] to 24-bit PCM WAV."""
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context=str(path))
    if arr.ndim == 1:
        nch = 1
        flat = arr
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        nch = int(arr.shape[1])
        flat = arr.reshape(-1)
    else:
        raise ValidationError(f"write_wav_pcm24 expects shape (N,) or (N, 2), got {arr.shape}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    scaled = np.clip(np.round(flat * 8388607.0), -8388607, 8388607).astype(np.int32)
    b0 = (scaled & 0xFF).astype(np.uint8)
    b1 = ((scaled >> 8) & 0xFF).astype(np.uint8)
    b2 = ((scaled >> 16) & 0xFF).astype(np.uint8)
    packed = np.stack([b0, b1, b2], axis=1).tobytes()
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(3)
        wf.setframerate(int(sr))
        wf.writeframes(packed)
    return p


def write_audio(
    path: str | Path,
    samples: np.ndarray,
    sr: int = 48000,
    output_format: str | None = None,
    bitrate: str = "192k",
) -> Path:
    """
    Write audio to WAV (16-bit, 24-bit, or 32-bit float) or FLAC / AAC / MP3 / OGG via FFmpeg.
    Format can be explicitly specified (`wav16`, `wav24`, `wav32f`, `flac`, `aac`, `mp3`, `ogg`)
    or inferred from file extension.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower().lstrip(".")
    fmt = (output_format or ext or "wav16").lower()

    if fmt in ("wav", "wav16"):
        return write_wav_pcm16(p, samples, sr=sr)
    if fmt == "wav24":
        return write_wav_pcm24(p, samples, sr=sr)

    # Use FFmpeg for wav32f, flac, aac, m4a, mp3, ogg
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context=str(p))
    nch = 1 if arr.ndim == 1 else int(arr.shape[1])

    with tempfile.TemporaryDirectory(prefix="soniforge_enc_") as tmpdir:
        tmp_wav = Path(tmpdir) / "in.wav"
        write_wav_pcm24(tmp_wav, arr, sr=sr)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ac", str(nch), "-ar", str(sr)]
        if fmt == "wav32f":
            cmd.extend(["-c:a", "pcm_f32le"])
        elif fmt == "flac":
            cmd.extend(["-c:a", "flac"])
        elif fmt in ("aac", "m4a"):
            cmd.extend(["-c:a", "aac", "-b:a", str(bitrate)])
        elif fmt == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", str(bitrate)])
        elif fmt == "ogg":
            cmd.extend(["-c:a", "libvorbis", "-b:a", str(bitrate)])
        else:
            raise ValidationError(f"Unsupported output_format '{fmt}'")
        cmd.append(str(p))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RenderError(f"FFmpeg audio export failed ({res.returncode}): {res.stderr.strip()}")
    return p
