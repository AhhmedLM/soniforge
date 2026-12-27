"""Envelopes, ADSR curves, and CineForge-compatible KeyframeTrack automation curves."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .types import ValidationError

EASING_PRESETS: tuple[str, ...] = (
    "linear",
    "smoothstep",
    "smootherstep",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "cinematic_push",
    "anticipate",
    "overshoot",
    "hold",
)

_PRESET_BEZIER: dict[str, tuple[float, float, float, float]] = {
    "ease_in": (0.42, 0.0, 1.0, 1.0),
    "ease_out": (0.0, 0.0, 0.58, 1.0),
    "ease_in_out": (0.42, 0.0, 0.58, 1.0),
    "cinematic_push": (0.22, 0.61, 0.36, 1.0),
    "anticipate": (0.36, -0.35, 0.66, 1.0),
    "overshoot": (0.34, 1.38, 0.64, 1.0),
}


def normalize_ease_spec(ease: str | list[float] | tuple[float, ...] | None) -> str | tuple[float, float, float, float]:
    """Validate and normalize a named easing preset or 4-float cubic-bezier coordinate list."""
    if ease is None:
        return "ease_in_out"
    if isinstance(ease, str):
        e = ease.strip().lower()
        if e not in EASING_PRESETS:
            raise ValidationError(f"Unknown easing preset '{ease}'. Available: {list(EASING_PRESETS)}")
        return e
    if isinstance(ease, (list, tuple)) and len(ease) == 4:
        p1x, p1y, p2x, p2y = (float(ease[0]), float(ease[1]), float(ease[2]), float(ease[3]))
        if not (0.0 <= p1x <= 1.0 and 0.0 <= p2x <= 1.0):
            raise ValidationError(f"Cubic-bezier p1x and p2x must be in [0, 1], got {ease!r}")
        return (p1x, p1y, p2x, p2y)
    raise ValidationError(f"Invalid easing spec {ease!r}; expected preset string or [p1x, p1y, p2x, p2y]")


def cubic_bezier(u: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    """Evaluate 1D CSS/cinema cubic-bezier Y(X=u) with Newton-Raphson + bisection fallback."""
    x = max(0.0, min(1.0, float(u)))
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    def _bx(t: float) -> float:
        mt = 1.0 - t
        return 3.0 * mt * mt * t * p1x + 3.0 * mt * t * t * p2x + t * t * t

    def _dbx(t: float) -> float:
        mt = 1.0 - t
        return 3.0 * mt * mt * p1x + 6.0 * mt * t * (p2x - p1x) + 3.0 * t * t * (1.0 - p2x)

    def _by(t: float) -> float:
        mt = 1.0 - t
        return 3.0 * mt * mt * t * p1y + 3.0 * mt * t * t * p2y + t * t * t

    t = x
    for _ in range(8):
        err = _bx(t) - x
        if abs(err) < 1e-6:
            return _by(t)
        d = _dbx(t)
        if abs(d) < 1e-6:
            break
        t = max(0.0, min(1.0, t - err / d))

    lo, hi = 0.0, 1.0
    t = x
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if _bx(mid) < x:
            lo = mid
        else:
            hi = mid
        t = mid
    return _by(t)


def ease_value(u: float, ease: str | list[float] | tuple[float, ...] | None = "ease_in_out") -> float:
    """Evaluate normalized progress u in [0, 1] through a named preset or cubic-bezier."""
    x = max(0.0, min(1.0, float(u)))
    spec = normalize_ease_spec(ease)
    if isinstance(spec, tuple):
        return cubic_bezier(x, *spec)
    if spec == "linear":
        return x
    if spec == "hold":
        return 0.0 if x < 1.0 else 1.0
    if spec == "smoothstep":
        return x * x * (3.0 - 2.0 * x)
    if spec == "smootherstep":
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
    return cubic_bezier(x, *_PRESET_BEZIER[spec])


class KeyframeTrack:
    """Scalar timeline automation curve (compatible with CineForge keyframe schema)."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        if not entries:
            raise ValidationError("KeyframeTrack requires at least one keyframe")
        parsed: list[tuple[float, float, str | tuple[float, float, float, float]]] = []
        has_trailing = False
        for idx, kf in enumerate(entries):
            if not isinstance(kf, dict) or "t" not in kf or "v" not in kf:
                raise ValidationError(f"Keyframe #{idx} must be a mapping with 't' and 'v'")
            t_val = float(kf["t"])
            v_val = float(kf["v"])
            if not (math.isfinite(t_val) and math.isfinite(v_val)):
                raise ValidationError(f"Keyframe #{idx} contains non-finite t or v")
            e_spec = normalize_ease_spec(kf.get("ease"))
            if idx == len(entries) - 1 and "ease" in kf and kf["ease"] is not None:
                has_trailing = True
            parsed.append((t_val, v_val, e_spec))

        parsed.sort(key=lambda item: item[0])
        self._frames = parsed
        self.has_trailing_ease = has_trailing

    def evaluate(self, t: float) -> float:
        tv = float(t)
        if tv <= self._frames[0][0]:
            return self._frames[0][1]
        if tv >= self._frames[-1][0]:
            return self._frames[-1][1]
        for i in range(len(self._frames) - 1):
            t0, v0, ease = self._frames[i]
            t1, v1, _ = self._frames[i + 1]
            if t0 <= tv <= t1:
                span = max(1e-9, t1 - t0)
                u = (tv - t0) / span
                w = ease_value(u, ease)
                return float(v0 + (v1 - v0) * w)
        return self._frames[-1][1]

    def evaluate_array(self, times: np.ndarray) -> np.ndarray:
        """Evaluate curve over a 1D array of timestamps (fast piecewise evaluation)."""
        t_arr = np.asarray(times, dtype=np.float64)
        out = np.empty_like(t_arr, dtype=np.float32)
        if len(self._frames) == 1:
            out.fill(self._frames[0][1])
            return out
        # Sample curve at 5ms resolution and linearly interpolate for ultra-fast audio-rate automation
        t_min = float(np.min(t_arr))
        t_max = float(np.max(t_arr))
        if t_max <= t_min:
            out.fill(self.evaluate(t_min))
            return out
        n_ctrl = max(16, min(4096, int(math.ceil((t_max - t_min) / 0.005)) + 1))
        ctrl_t = np.linspace(t_min, t_max, n_ctrl, dtype=np.float64)
        ctrl_v = np.array([self.evaluate(float(x)) for x in ctrl_t], dtype=np.float64)
        return np.interp(t_arr, ctrl_t, ctrl_v).astype(np.float32)


def adsr_envelope(
    n_samples: int,
    sr: int,
    attack_ms: float = 5.0,
    decay_ms: float = 80.0,
    sustain: float = 0.4,
    release_ms: float = 120.0,
    curve: float = 1.6,
) -> np.ndarray:
    """Generate a smooth exponential/shaped ADSR amplitude envelope of exact length n_samples."""
    n = max(1, int(n_samples))
    env = np.zeros(n, dtype=np.float32)
    a = min(n, max(1, int(round(max(0.1, attack_ms) * sr / 1000.0))))
    r = min(max(1, n - a), max(1, int(round(max(0.5, release_ms) * sr / 1000.0))))
    d = min(max(0, n - a - r), max(0, int(round(max(0.0, decay_ms) * sr / 1000.0))))
    s_len = max(0, n - a - d - r)
    sus = float(np.clip(sustain, 0.0, 1.0))

    # Smooth convex attack
    env[:a] = np.power(np.linspace(0.0, 1.0, a, dtype=np.float32), 1.0 / max(0.3, curve))
    pos = a
    if d > 0:
        u = np.linspace(0.0, 1.0, d, dtype=np.float32)
        env[pos : pos + d] = sus + (1.0 - sus) * np.power(1.0 - u, max(0.5, curve))
        pos += d
    if s_len > 0:
        env[pos : pos + s_len] = sus
        pos += s_len
    rem = n - pos
    if rem > 0:
        start_lvl = float(env[pos - 1]) if pos > 0 else 1.0
        u = np.linspace(0.0, 1.0, rem, dtype=np.float32)
        env[pos:] = start_lvl * np.power(1.0 - u, max(0.8, curve))
    return env


def exp_decay_envelope(n_samples: int, sr: int, attack_ms: float = 2.0, tau_ms: float = 80.0) -> np.ndarray:
    """Fast natural physical impact/percussive decay envelope (instant attack + exponential tail)."""
    n = max(1, int(n_samples))
    t = np.arange(n, dtype=np.float32) / float(sr)
    tau = max(1e-4, float(tau_ms) / 1000.0)
    env = np.exp(-t / tau).astype(np.float32)
    att = min(n, max(1, int(round(max(0.1, attack_ms) * sr / 1000.0))))
    if att > 1:
        env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    # Soft de-click tail fade on last 4ms
    fade = min(n // 4, max(4, int(round(0.004 * sr))))
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return env


def apply_fades(samples: np.ndarray, sr: int, fade_in_ms: float = 2.0, fade_out_ms: float = 6.0) -> np.ndarray:
    """Apply click-free cosine-shaped fade-in and fade-out to mono or stereo audio."""
    out = np.asarray(samples, dtype=np.float32).copy()
    n = out.shape[0]
    if n < 4:
        return out
    fi = min(n // 2, int(round(max(0.0, fade_in_ms) * sr / 1000.0)))
    fo = min(n // 2, int(round(max(0.0, fade_out_ms) * sr / 1000.0)))
    if fi > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float32)))
        out[:fi] *= ramp[:, None] if out.ndim == 2 else ramp
    if fo > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float32)))
        out[-fo:] *= ramp[:, None] if out.ndim == 2 else ramp
    return out
