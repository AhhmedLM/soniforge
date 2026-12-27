"""Declarative YAML Custom Multi-Layer SFX Recipe Composer (Transient + Body + Tail)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, db_to_linear, ensure_stereo, load_audio
from ..core.envelopes import adsr_envelope, apply_fades, exp_decay_envelope
from ..core.types import CustomRecipeSpec, RecipeLayerSpec, ValidationError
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

VALID_LAYER_ROLES = {"transient", "body", "tail", "sub", "texture"}
VALID_LAYER_GENERATORS = {
    "modal",
    "noise_band",
    "granular",
    "pitch_drop",
    "karplus",
    "fm_metal",
    "sub_sweep",
    "sample",
}
BANNED_RAW_GENERATORS = {"sine", "sin", "square", "saw", "sawtooth", "triangle", "beep", "tone"}


def _apply_layer_filter(sig: np.ndarray, sr: int, fcfg: dict[str, Any]) -> np.ndarray:
    if not fcfg:
        return sig
    kind = str(fcfg.get("kind", fcfg.get("type", "bandpass"))).lower()
    low_hz = float(fcfg.get("low_hz", fcfg.get("cutoff_hz", 200.0)))
    high_hz = float(fcfg.get("high_hz", fcfg.get("cutoff_hz", 5000.0)))
    order = int(fcfg.get("order", 3))
    return butter_filter(sig, sr, kind=kind, low_hz=low_hz, high_hz=high_hz, order=order)


def _apply_layer_envelope(sig: np.ndarray, sr: int, ecfg: dict[str, Any]) -> np.ndarray:
    n = sig.shape[0]
    if not ecfg:
        return apply_fades(sig, sr, fade_in_ms=1.5, fade_out_ms=6.0)
    if "tau_ms" in ecfg:
        env = exp_decay_envelope(
            n, sr, attack_ms=float(ecfg.get("attack_ms", 1.5)), tau_ms=float(ecfg["tau_ms"])
        )
    else:
        env = adsr_envelope(
            n,
            sr,
            attack_ms=float(ecfg.get("attack_ms", 4.0)),
            decay_ms=float(ecfg.get("decay_ms", 90.0)),
            sustain=float(ecfg.get("sustain", 0.35)),
            release_ms=float(ecfg.get("release_ms", 120.0)),
            curve=float(ecfg.get("curve", 1.5)),
        )
    return sig * (env[:, None] if sig.ndim == 2 else env)


def _synthesize_layer(
    layer: RecipeLayerSpec,
    sr: int,
    rng: np.random.RandomState,
    pitch_mult: float = 1.0,
    timbre_shift: float = 0.0,
) -> np.ndarray:
    gen = layer.generator.strip().lower()
    if gen in BANNED_RAW_GENERATORS:
        raise ValidationError(
            f"Raw single-oscillator generator '{gen}' is banned in SoniForge recipes; "
            "use physical generators (modal, noise_band, granular, pitch_drop, karplus, fm_metal, sub_sweep, sample)."
        )
    if gen not in VALID_LAYER_GENERATORS:
        raise ValidationError(
            f"Unknown recipe layer generator '{gen}'. Available: {sorted(VALID_LAYER_GENERATORS)}"
        )

    n = max(32, int(round(max(0.015, layer.duration_s) * sr)))
    p = layer.params

    if gen == "modal":
        mono = modal_resonator(
            n,
            sr,
            base_hz=float(p.get("base_hz", 260.0)) * pitch_mult,
            material=str(p.get("material", "wood")),
            decay_s=float(p.get("decay_s", layer.duration_s * 0.55)),
            brightness=float(np.clip(float(p.get("brightness", 0.6)) + timbre_shift, 0.05, 1.0)),
            detune_spread=float(p.get("detune_spread", 0.018)),
            rng=rng,
        )
        sig = make_stereo_micro_width(mono, sr, delay_ms=0.6, diff_gain=0.08, rng=rng)
    elif gen == "noise_band":
        color = str(p.get("color", "pink"))
        raw = colored_noise(n, color=color, rng=rng)
        lo = float(p.get("low_hz", 300.0)) * (1.0 + 0.25 * timbre_shift)
        hi = float(p.get("high_hz", 4200.0)) * (1.0 + 0.25 * timbre_shift)
        filt = butter_filter(raw, sr, kind=str(p.get("filter_kind", "bandpass")), low_hz=max(20.0, lo), high_hz=max(lo + 40.0, hi), order=int(p.get("order", 3)))
        sig = make_stereo_micro_width(filt, sr, delay_ms=1.1, diff_gain=0.14, rng=rng)
    elif gen == "granular":
        sig = granular_scatter(
            n,
            sr,
            grain_count=int(p.get("grain_count", 28)),
            grain_ms=(float(p.get("grain_min_ms", 5.0)), float(p.get("grain_max_ms", 20.0))),
            freq_range=(
                float(p.get("low_hz", 800.0)) * pitch_mult,
                float(p.get("high_hz", 6200.0)) * pitch_mult,
            ),
            cluster_decay=float(p.get("cluster_decay", 2.0)),
            material=p.get("material"),
            stereo=True,
            rng=rng,
        )
    elif gen == "pitch_drop":
        mono = pitch_drop_body(
            n,
            sr,
            start_hz=float(p.get("start_hz", 180.0)) * pitch_mult,
            end_hz=float(p.get("end_hz", 42.0)) * pitch_mult,
            sweep_ms=float(p.get("sweep_ms", 55.0)),
            decay_ms=float(p.get("decay_ms", layer.duration_s * 550.0)),
            harmonic_2=float(p.get("harmonic_2", 0.28)),
            drive=float(p.get("drive", 1.35)),
        )
        sig = ensure_stereo(mono)
    elif gen == "karplus":
        mono = karplus_strong(
            n,
            sr,
            freq_hz=float(p.get("freq_hz", 180.0)) * pitch_mult,
            damping=float(p.get("damping", 0.992)),
            brightness=float(np.clip(float(p.get("brightness", 0.6)) + timbre_shift, 0.05, 0.95)),
            excitation=str(p.get("excitation", "noise")),
            rng=rng,
        )
        sig = make_stereo_micro_width(mono, sr, delay_ms=0.7, diff_gain=0.10, rng=rng)
    elif gen == "fm_metal":
        mono = fm_inharmonic(
            n,
            sr,
            carrier_hz=float(p.get("carrier_hz", 420.0)) * pitch_mult,
            mod_ratio=float(p.get("mod_ratio", 2.73)),
            mod_index_start=float(p.get("mod_index_start", 5.0)),
            mod_index_end=float(p.get("mod_index_end", 0.35)),
            decay_s=float(p.get("decay_s", layer.duration_s * 0.6)),
            pitch_bend_ratio=float(p.get("pitch_bend_ratio", 1.0)),
        )
        sig = make_stereo_micro_width(mono, sr, delay_ms=0.9, diff_gain=0.12, rng=rng)
    elif gen == "sub_sweep":
        t = np.arange(n, dtype=np.float64) / float(sr)
        u = t / max(1e-4, n / float(sr))
        f0 = float(p.get("start_hz", 95.0)) * pitch_mult
        f1 = float(p.get("end_hz", 32.0)) * pitch_mult
        curve = float(p.get("curve", 1.6))
        f_t = f0 + (f1 - f0) * np.power(u, curve)
        ph = 2.0 * math.pi * np.cumsum(f_t) / float(sr)
        mono = (np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.1 * np.sin(3.0 * ph)).astype(np.float32)
        sig = ensure_stereo(soft_saturate(mono, drive=float(p.get("drive", 1.5))))
    elif gen == "sample":
        spath = layer.sample or p.get("path")
        if not spath:
            raise ValidationError("Recipe layer with generator='sample' requires 'sample' path")
        loaded, _ = load_audio(spath, target_sr=sr, channels=2)
        if loaded.shape[0] >= n:
            sig = loaded[:n]
        else:
            sig = np.zeros((n, 2), dtype=np.float32)
            sig[: loaded.shape[0]] = loaded
    else:
        raise ValidationError(f"Unsupported generator '{gen}'")

    sig = _apply_layer_filter(sig, sr, layer.filter)
    sig = _apply_layer_envelope(sig, sr, layer.envelope)
    if layer.saturation > 0.01:
        sig = soft_saturate(sig, drive=1.0 + float(layer.saturation) * 2.5)

    # Equal-power stereo pan adjustment
    pan = float(np.clip(layer.pan, -1.0, 1.0))
    if abs(pan) > 1e-3:
        ang = (pan + 1.0) * 0.25 * math.pi
        mono_s = sig.mean(axis=1)
        sig = np.stack([mono_s * math.cos(ang), mono_s * math.sin(ang)], axis=1).astype(np.float32)

    gain_lin = db_to_linear(layer.gain_db)
    return (sig * gain_lin).astype(np.float32)


def synthesize_custom_recipe(
    recipe: CustomRecipeSpec,
    sr: int | None = None,
    variation: int | None = None,
) -> np.ndarray:
    """Render a CustomRecipeSpec into a stereo (N, 2) float32 array with optional round-robin variation."""
    if not recipe.layers:
        raise ValidationError(f"Custom recipe '{recipe.name}' has no layers")
    sample_rate = int(sr or recipe.sample_rate)
    var_idx = int(variation if variation is not None else recipe.variation)
    rng = np.random.RandomState(int(recipe.seed) + var_idx * 7919)

    pitch_st = float(rng.uniform(-recipe.pitch_jitter_st, recipe.pitch_jitter_st)) if recipe.pitch_jitter_st > 0 else 0.0
    if var_idx > 0 and recipe.pitch_jitter_st == 0.0:
        # Subtle micro-variation on explicit round-robin requests
        pitch_st = float(rng.uniform(-0.45, 0.45))
    pitch_mult = 2.0 ** (pitch_st / 12.0)
    timbre_shift = float(rng.uniform(-recipe.timbre_jitter, recipe.timbre_jitter)) if recipe.timbre_jitter > 0 else 0.0

    rendered_layers: list[tuple[int, np.ndarray]] = []
    max_end = 0
    for layer in recipe.layers:
        offset = max(0, int(round(max(0.0, layer.delay_ms) * sample_rate / 1000.0)))
        buf = _synthesize_layer(layer, sample_rate, rng=rng, pitch_mult=pitch_mult, timbre_shift=timbre_shift)
        rendered_layers.append((offset, buf))
        max_end = max(max_end, offset + buf.shape[0])

    if recipe.duration is not None:
        total_n = max(32, int(round(float(recipe.duration) * sample_rate)))
    else:
        total_n = max(32, max_end)

    out = np.zeros((total_n, 2), dtype=np.float32)
    for offset, buf in rendered_layers:
        if offset >= total_n:
            continue
        end = min(total_n, offset + buf.shape[0])
        out[offset:end] += buf[: end - offset]

    if recipe.gain_jitter_db > 0.0:
        out *= db_to_linear(float(rng.uniform(-recipe.gain_jitter_db, recipe.gain_jitter_db)))

    out = apply_fades(out, sample_rate, fade_in_ms=1.0, fade_out_ms=5.0)
    out = normalize_peak(out, target_dbfs=recipe.normalize_peak_dbfs)
    assert_finite_audio(out, context=f"custom recipe '{recipe.name}'")
    return out.astype(np.float32)
