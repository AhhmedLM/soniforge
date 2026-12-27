"""Optional ElevenLabs Sound Effects REST provider (zero extra dependencies, SHA-256 disk caching)."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from ..core.audio_io import load_audio
from ..core.types import ProviderError, SFXEventSpec
from .base import BaseAudioProvider, compute_cache_key, load_cached_audio, save_cached_audio

ELEVENLABS_SFX_URL = "https://api.elevenlabs.io/v1/sound-generation"


class ElevenLabsProvider(BaseAudioProvider):
    """
    Optional AI SFX provider using ElevenLabs Sound Generation API.
    Activated only when `SONIFORGE_ELEVENLABS_API_KEY` or `ELEVENLABS_API_KEY` is set.
    Caches responses on disk by SHA-256 prompt/params hash so repeat renders cost zero credits.
    """

    name = "elevenlabs"

    def _api_key(self) -> str | None:
        return os.environ.get("SONIFORGE_ELEVENLABS_API_KEY") or os.environ.get("ELEVENLABS_API_KEY")

    def is_available(self) -> bool:
        return bool(self._api_key())

    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        api_key = self._api_key()
        if not api_key:
            raise ProviderError(
                "ElevenLabs provider requires SONIFORGE_ELEVENLABS_API_KEY (or ELEVENLABS_API_KEY) environment variable"
            )
        prompt = event.prompt or (event.sfx.replace("_", " ") if event.sfx else None)
        if not prompt:
            raise ProviderError("ElevenLabs provider requires 'prompt' (or 'sfx') description")

        payload: dict[str, object] = {"text": prompt}
        if event.duration is not None:
            payload["duration_seconds"] = float(np.clip(event.duration, 0.5, 22.0))
        if "prompt_influence" in event.params:
            payload["prompt_influence"] = float(event.params["prompt_influence"])

        cache_key = compute_cache_key(self.name, {**payload, "variation": event.variation or 0})
        cached = load_cached_audio(cache_key, sr=sr)
        if cached is not None:
            return cached

        url = os.environ.get("SONIFORGE_ELEVENLABS_URL", ELEVENLABS_SFX_URL)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw_bytes = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"ElevenLabs API request failed: {exc}") from exc

        with tempfile.TemporaryDirectory(prefix="soniforge_11l_") as tmpdir:
            tmp_mp3 = Path(tmpdir) / "out.mp3"
            tmp_mp3.write_bytes(raw_bytes)
            audio, _ = load_audio(tmp_mp3, target_sr=sr, channels=2)

        save_cached_audio(cache_key, audio, sr=sr)
        return audio.astype(np.float32)
