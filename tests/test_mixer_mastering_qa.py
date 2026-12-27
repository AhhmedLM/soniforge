"""Tests for 5-bus mixer, dialogue sidechain ducking, stems export, 2-pass mastering, and visual Audio QA sheet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from soniforge.core.audio_io import write_wav_pcm16
from soniforge.core.types import (
    DialogueTrackSpec,
    MasteringConfig,
    RoomConfig,
    SceneAudioConfig,
    SFXEventSpec,
    SoundscapeSpanSpec,
)
from soniforge.mix.mixer import mix_scene_buses
from soniforge.pipeline import render_scene
from soniforge.qa.visualizer import inspect_audio


def _make_speech_wav(path: Path, dur: float = 1.0, sr: int = 48000) -> Path:
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    sig = (0.35 * np.sin(2 * np.pi * 180 * t) + 0.25 * np.sin(2 * np.pi * 620 * t) + 0.15 * np.sin(2 * np.pi * 2400 * t)).astype(np.float32)
    return write_wav_pcm16(path, sig, sr=sr)


def test_sidechain_ducking_attenuates_ambience_during_dialogue(tmp_path: Path) -> None:
    dlg_wav = _make_speech_wav(tmp_path / "line.wav", dur=1.0, sr=24000)

    cfg_duck = SceneAudioConfig(
        duration=2.5,
        sample_rate=24000,
        channels=2,
        soundscape_spans=[SoundscapeSpanSpec(kind="rain_storm", start=0.0, end=2.5, gain_db=-10.0)],
        dialogue=[DialogueTrackSpec(path=str(dlg_wav), at=0.8, voice_fx="voice_clean")],
        mastering=MasteringConfig(duck_dialogue_db=-9.0),
    )
    cfg_noduck = SceneAudioConfig(
        duration=2.5,
        sample_rate=24000,
        channels=2,
        soundscape_spans=[SoundscapeSpanSpec(kind="rain_storm", start=0.0, end=2.5, gain_db=-10.0)],
        dialogue=[DialogueTrackSpec(path=str(dlg_wav), at=0.8, voice_fx="voice_clean")],
        mastering=MasteringConfig(duck_dialogue_db=0.0),
    )
    m_duck = mix_scene_buses(cfg_duck)
    m_no = mix_scene_buses(cfg_noduck)

    # During [1.0s .. 1.6s] ambience stem must be significantly quieter when ducking is enabled
    a0, a1 = int(1.0 * 24000), int(1.6 * 24000)
    rms_duck = float(np.sqrt(np.mean(m_duck.stems["ambience"][a0:a1] ** 2)))
    rms_no = float(np.sqrt(np.mean(m_no.stems["ambience"][a0:a1] ** 2)))
    assert rms_duck < rms_no * 0.65


def test_full_scene_render_stems_mastering_and_visual_qa_sheet(tmp_path: Path) -> None:
    dlg_wav = _make_speech_wav(tmp_path / "hero.wav", dur=0.9, sr=48000)
    cfg = SceneAudioConfig(
        duration=3.0,
        sample_rate=48000,
        channels=2,
        soundscape_spans=[SoundscapeSpanSpec(kind="night_city", start=0.0, end=3.0, gain_db=-15.0)],
        room=RoomConfig(preset="alley_slapback", wet_mix=0.25),
        dialogue=[DialogueTrackSpec(path=str(dlg_wav), at=0.5, voice_fx="voice_cinematic_warm")],
        foley=[
            SFXEventSpec(at=0.20, sfx="footstep_concrete", pan=-0.4, variation=0, pitch_jitter_st=0.45, gain_db=-3.5),
            SFXEventSpec(at=0.60, sfx="footstep_concrete", pan=0.0, variation=1, pitch_jitter_st=0.45, gain_db=-3.5),
            SFXEventSpec(at=1.00, sfx="footstep_concrete", pan=0.4, variation=2, pitch_jitter_st=0.45, gain_db=-3.5),
        ],
        sfx=[SFXEventSpec(at=1.65, sfx="door_wood_slam", pan=0.2, gain_db=-2.0)],
        cinema_fx=[SFXEventSpec(at=1.65, sfx="sub_boom", gain_db=-4.0)],
        mastering=MasteringConfig(
            preset="cinema_stream",
            loudnorm_mode="two_pass",
            soft_knee_compressor={"enabled": True, "threshold_db": -12.0, "ratio": 2.4},
            duck_dialogue_db=-6.0,
        ),
    )

    out_wav = tmp_path / "scene_master.wav"
    stems_dir = tmp_path / "stems"
    qa_dir = tmp_path / "qa"
    res = render_scene(cfg, out_path=out_wav, stems_dir=stems_dir, qa_dir=qa_dir)

    assert Path(res.output_path).exists()
    assert res.event_count == 6
    assert (stems_dir / "dialogue.wav").exists()
    assert (stems_dir / "foley.wav").exists()
    assert (stems_dir / "sfx.wav").exists()
    assert (stems_dir / "ambience.wav").exists()
    assert res.qa_report is not None
    assert res.qa_report.has_nan_or_inf is False
    assert res.qa_report.clipped_samples == 0
    assert res.qa_report.true_peak_dbtp <= -0.9
    assert res.qa_report.phase_correlation > 0.1
    assert res.qa_report.qa_sheet_path is not None
    sheet_p = Path(res.qa_report.qa_sheet_path)
    assert sheet_p.exists()
    with Image.open(sheet_p) as im:
        assert im.size == (1600, 1000)

    rep_json = json.loads((qa_dir / "qa_report.json").read_text(encoding="utf-8"))
    assert rep_json["sample_rate"] == 48000
    assert rep_json["channels"] == 2

    # Also verify FLAC export + standalone inspect_audio
    cfg.mastering.output_format = "flac"
    flac_out = tmp_path / "scene_master.flac"
    render_scene(cfg, out_path=flac_out)
    assert flac_out.exists() and flac_out.stat().st_size > 10_000
    rep_flac = inspect_audio(flac_out, out_dir=tmp_path / "qa_flac", target_lufs=-16.0)
    assert rep_flac.status != "fail"
