"""Tests for custom YAML multi-layer SFX Composer, 8 Voice FX chains, 3D spatial panner, Doppler, and reverb."""

from __future__ import annotations

import numpy as np
import pytest

from soniforge.core.types import CustomRecipeSpec, RecipeLayerSpec, RoomConfig, ValidationError
from soniforge.spatial.acoustics import apply_room_reverb
from soniforge.spatial.panner import apply_distance_attenuation, apply_doppler, spatialize_stereo
from soniforge.synth.composer import synthesize_custom_recipe
from soniforge.synth.registry import synthesize_sfx
from soniforge.voice.processor import VOICE_FX_PRESETS, process_voice


def test_custom_multi_layer_recipe_synthesis() -> None:
    recipe = CustomRecipeSpec(
        name="cursed_impact",
        sample_rate=24000,
        layers=[
            RecipeLayerSpec(role="transient", generator="noise_band", duration_s=0.05, params={"color": "white", "low_hz": 1600, "high_hz": 8000}),
            RecipeLayerSpec(role="body", generator="modal", delay_ms=2.0, duration_s=0.35, params={"base_hz": 240, "material": "steel"}),
            RecipeLayerSpec(role="sub", generator="pitch_drop", duration_s=0.30, params={"start_hz": 140, "end_hz": 36}),
            RecipeLayerSpec(role="tail", generator="granular", delay_ms=20.0, duration_s=0.40, params={"grain_count": 18, "material": "glass"}),
        ],
    )
    out = synthesize_custom_recipe(recipe, sr=24000, variation=0)
    assert out.ndim == 2 and out.shape[1] == 2
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) > 0.3


def test_banned_raw_sine_generator_rejected() -> None:
    bad = CustomRecipeSpec(
        name="bad_beep",
        layers=[RecipeLayerSpec(role="body", generator="sine", duration_s=0.3)],
    )
    with pytest.raises(ValidationError, match="banned"):
        synthesize_custom_recipe(bad, sr=24000)


@pytest.mark.parametrize("voice_preset", VOICE_FX_PRESETS)
def test_all_voice_fx_presets(voice_preset: str) -> None:
    sr = 24000
    t = np.arange(int(0.5 * sr), dtype=np.float32) / sr
    # Speech-like multi-formant test signal
    speech = (0.4 * np.sin(2 * np.pi * 160 * t) + 0.3 * np.sin(2 * np.pi * 520 * t) + 0.2 * np.sin(2 * np.pi * 2200 * t)).astype(np.float32)
    out = process_voice(speech, sr=sr, preset=voice_preset)
    assert out.shape == (len(speech), 2)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) > 0.02


def test_spatializer_pan_distance_doppler_and_reverb() -> None:
    sr = 24000
    clip = synthesize_sfx("door_wood_slam", sr=sr, duration=0.4)

    # Hard right panning makes right channel markedly louder than left
    panned_r = spatialize_stereo(clip, sr=sr, pan=0.85, distance_m=1.5)
    assert float(np.sqrt(np.mean(panned_r[:, 1] ** 2))) > float(np.sqrt(np.mean(panned_r[:, 0] ** 2))) * 2.0

    # Keyframed pan sweep L -> R
    swept = spatialize_stereo(
        clip,
        sr=sr,
        keyframes={"pan": [{"t": 0.0, "v": -0.8, "ease": "linear"}, {"t": 0.4, "v": 0.8}]},
    )
    assert swept.shape == clip.shape
    assert np.all(np.isfinite(swept))

    # Distance rolloff attenuates signal vs close source
    close = apply_distance_attenuation(clip, sr=sr, distance_m=1.5)
    far = apply_distance_attenuation(clip, sr=sr, distance_m=12.0)
    assert float(np.sqrt(np.mean(far ** 2))) < float(np.sqrt(np.mean(close ** 2))) * 0.5

    # Doppler approaching shortens clip (higher pitch); receding lengthens clip
    appr = apply_doppler(clip, doppler_mps=25.0)
    rec = apply_doppler(clip, doppler_mps=-25.0)
    assert len(appr) < len(clip) < len(rec)

    # Reverb adds diffused energy cleanly
    wet = apply_room_reverb(clip, RoomConfig(preset="stone_cathedral", wet_mix=0.4), sr=sr, keep_length=False)
    assert wet.shape[0] > clip.shape[0]
    assert np.all(np.isfinite(wet))
