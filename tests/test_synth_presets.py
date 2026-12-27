"""Exhaustive verification of all 64 physical SFX presets, 12 soundscapes, and round-robin variation."""

from __future__ import annotations

import numpy as np
import pytest

from soniforge.core.types import RoomConfig
from soniforge.soundscape.generator import SOUNDSCAPE_PRESETS, synthesize_soundscape
from soniforge.spatial.acoustics import ROOM_PRESETS, generate_room_ir
from soniforge.synth.registry import SFX_PRESETS, list_sfx_presets, synthesize_sfx


def test_preset_catalog_counts() -> None:
    assert len(SFX_PRESETS) == 64
    assert len(SOUNDSCAPE_PRESETS) == 12
    assert len(ROOM_PRESETS) == 10
    assert len(list_sfx_presets()) == 64


@pytest.mark.parametrize("preset_name", sorted(SFX_PRESETS))
def test_every_sfx_preset_renders_clean_finite_stereo(preset_name: str) -> None:
    sig = synthesize_sfx(preset_name, sr=24000, duration=0.35, variation=0)
    assert sig.ndim == 2 and sig.shape[1] == 2
    assert sig.shape[0] > 100
    assert np.all(np.isfinite(sig)), f"Preset {preset_name} emitted NaN/Inf"
    peak = float(np.max(np.abs(sig)))
    assert 0.05 < peak <= 1.0, f"Preset {preset_name} unexpected peak={peak}"


def test_round_robin_variations_are_distinct() -> None:
    v0 = synthesize_sfx("footstep_concrete", sr=24000, duration=0.25, variation=0, pitch_jitter_st=0.5, timbre_jitter=0.1)
    v1 = synthesize_sfx("footstep_concrete", sr=24000, duration=0.25, variation=1, pitch_jitter_st=0.5, timbre_jitter=0.1)
    v2 = synthesize_sfx("footstep_concrete", sr=24000, duration=0.25, variation=2, pitch_jitter_st=0.5, timbre_jitter=0.1)
    n = min(len(v0), len(v1), len(v2))
    assert float(np.mean(np.abs(v0[:n] - v1[:n]))) > 0.01
    assert float(np.mean(np.abs(v1[:n] - v2[:n]))) > 0.01


@pytest.mark.parametrize("sc_name", sorted(SOUNDSCAPE_PRESETS))
def test_every_soundscape_renders_clean_positive_phase_stereo(sc_name: str) -> None:
    bed = synthesize_soundscape(sc_name, duration=1.0, sr=24000)
    assert bed.shape == (24000, 2)
    assert np.all(np.isfinite(bed))
    assert float(np.max(np.abs(bed))) > 0.01
    # Ensure stereo correlation is healthy (non-cancelling in mono)
    corr = float(np.corrcoef(bed[:, 0], bed[:, 1])[0, 1])
    assert corr > 0.10, f"Soundscape {sc_name} phase correlation too low: {corr}"


@pytest.mark.parametrize("room_name", sorted(ROOM_PRESETS))
def test_every_room_ir_is_finite_and_normalized(room_name: str) -> None:
    ir = generate_room_ir(RoomConfig(preset=room_name, wet_mix=0.3), sr=24000)
    assert ir.ndim == 2 and ir.shape[1] == 2
    assert np.all(np.isfinite(ir))
    assert float(np.max(np.abs(ir))) > 0.005
