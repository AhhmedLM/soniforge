"""Tests for pluggable provider registry: DSP, external sample, local command hook, disk cache, and ElevenLabs fallback."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from soniforge.core.audio_io import write_wav_pcm16
from soniforge.core.types import ProviderError, SFXEventSpec
from soniforge.providers.base import resolve_event_audio
from soniforge.synth.registry import synthesize_sfx


def test_sample_provider_loads_and_pitch_shifts(tmp_path: Path) -> None:
    sig = synthesize_sfx("door_latch_click", sr=24000, duration=0.2)
    wav_p = write_wav_pcm16(tmp_path / "click.wav", sig, sr=24000)

    ev = SFXEventSpec(provider="sample", sample=str(wav_p), pitch_semitones=2.0)
    out = resolve_event_audio(ev, sr=24000)
    assert out.ndim == 2 and out.shape[1] == 2
    assert len(out) < len(sig)
    assert np.all(np.isfinite(out))


def test_command_provider_executes_and_caches(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SONIFORGE_CACHE_DIR", str(tmp_path / "cache"))
    script = tmp_path / "mock_gen.py"
    counter_file = tmp_path / "count.txt"
    script.write_text(
        "import sys, wave, math, struct, pathlib\n"
        f"cf = pathlib.Path({str(counter_file)!r})\n"
        "cf.write_text(str(int(cf.read_text()) + 1 if cf.exists() else 1))\n"
        "out = sys.argv[1]\n"
        "with wave.open(out, 'wb') as wf:\n"
        "    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)\n"
        "    frames = b''.join(struct.pack('<h', int(12000 * math.sin(2*math.pi*440*i/24000))) for i in range(4800))\n"
        "    wf.writeframes(frames)\n",
        encoding="utf-8",
    )
    cmd_tpl = f"{sys.executable} {script} {{out}}"
    ev = SFXEventSpec(provider="command", prompt="custom metallic scrape", duration=0.2, params={"command": cmd_tpl})

    a1 = resolve_event_audio(ev, sr=24000)
    a2 = resolve_event_audio(ev, sr=24000)
    assert a1.shape[0] > 1000
    assert a1.shape == a2.shape
    # Second call MUST hit SHA-256 disk cache so script runs only once!
    assert counter_file.read_text().strip() == "1"


def test_elevenlabs_fallback_to_dsp_and_strict_mode(monkeypatch) -> None:
    monkeypatch.delenv("SONIFORGE_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

    # Graceful fallback when fallback_sfx is provided and strict_provider is False
    ev_fb = SFXEventSpec(
        provider="elevenlabs",
        prompt="heavy dragon stomp",
        fallback_sfx="stone_slab_impact",
        strict_provider=False,
    )
    audio = resolve_event_audio(ev_fb, sr=24000)
    assert audio.shape[1] == 2 and float(np.max(np.abs(audio))) > 0.1

    # Strict provider raises ProviderError when credentials are missing
    ev_strict = SFXEventSpec(
        provider="elevenlabs",
        prompt="heavy dragon stomp",
        fallback_sfx="stone_slab_impact",
        strict_provider=True,
    )
    with pytest.raises(ProviderError):
        resolve_event_audio(ev_strict, sr=24000)
