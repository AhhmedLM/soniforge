"""AudioProvider protocol, SHA-256 disk caching, provider registry, and graceful DSP fallback."""

from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..core.audio_io import assert_finite_audio, ensure_stereo, load_audio, write_wav_pcm24
from ..core.types import ProviderError, SFXEventSpec, ValidationError


class BaseAudioProvider(ABC):
    """Abstract interface for any SoniForge audio source/generator backend."""

    name: str = "base"

    def is_available(self) -> bool:
        return True

    @abstractmethod
    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        """Return stereo (N, 2) float32 audio array for the given SFXEventSpec."""


def compute_cache_key(provider_name: str, payload: dict[str, Any]) -> str:
    """Stable SHA-256 hash used to cache external/AI provider generations locally."""
    encoded = json.dumps({"provider": provider_name, **payload}, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def get_cache_dir() -> Path:
    root = os.environ.get("SONIFORGE_CACHE_DIR")
    if root:
        p = Path(root)
    else:
        p = Path.cwd() / ".soniforge_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_cached_audio(cache_key: str, sr: int) -> np.ndarray | None:
    wav_path = get_cache_dir() / f"{cache_key}.wav"
    if not wav_path.exists():
        return None
    arr, _ = load_audio(wav_path, target_sr=sr, channels=2)
    return ensure_stereo(arr)


def save_cached_audio(cache_key: str, samples: np.ndarray, sr: int) -> Path:
    wav_path = get_cache_dir() / f"{cache_key}.wav"
    return write_wav_pcm24(wav_path, ensure_stereo(samples), sr=sr)


class ProviderRegistry:
    """Registry of audio generation backends (dsp, sample, elevenlabs, command, http, custom)."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseAudioProvider] = {}

    def register(self, provider: BaseAudioProvider) -> None:
        self._providers[provider.name.strip().lower()] = provider

    def get(self, name: str) -> BaseAudioProvider:
        k = name.strip().lower()
        if k not in self._providers:
            raise ValidationError(
                f"Unknown audio provider '{name}'. Available: {sorted(self._providers)}"
            )
        return self._providers[k]

    def list_providers(self) -> dict[str, bool]:
        return {k: v.is_available() for k, v in sorted(self._providers.items())}


_DEFAULT_REGISTRY: ProviderRegistry | None = None


def default_registry() -> ProviderRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        from .dsp_provider import DSPProvider
        from .elevenlabs import ElevenLabsProvider
        from .external import CommandProvider, HTTPProvider
        from .sample_provider import SampleProvider

        reg = ProviderRegistry()
        reg.register(DSPProvider())
        reg.register(SampleProvider())
        reg.register(ElevenLabsProvider())
        reg.register(CommandProvider())
        reg.register(HTTPProvider())
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY


def resolve_event_audio(
    event: SFXEventSpec,
    sr: int = 48000,
    event_index: int = 0,
    registry: ProviderRegistry | None = None,
) -> np.ndarray:
    """
    Generate or load stereo (N, 2) float32 audio for an SFXEventSpec through the provider registry.
    If an optional external/AI provider is unavailable or errors and `strict_provider=False`,
    falls back cleanly to `fallback_sfx` (or `sfx`) via offline DSP!
    """
    reg = registry or default_registry()
    pname = (event.provider or "dsp").strip().lower()
    provider = reg.get(pname)

    try:
        audio = provider.generate(event, sr=sr, event_index=event_index)
        audio = ensure_stereo(audio)
        assert_finite_audio(audio, context=f"provider '{pname}' event #{event_index}")
        return audio
    except ProviderError:
        if event.strict_provider or pname in ("dsp", "sample"):
            raise
        fb_preset = event.fallback_sfx or event.sfx
        if not fb_preset and not event.layers and not event.recipe:
            raise
        # Graceful offline DSP fallback
        fb_event = SFXEventSpec(
            at=event.at,
            bus=event.bus,
            sfx=fb_preset,
            recipe=event.recipe,
            layers=event.layers,
            provider="dsp",
            duration=event.duration,
            params=event.params,
            pitch_semitones=event.pitch_semitones,
            pitch_jitter_st=event.pitch_jitter_st,
            timbre_jitter=event.timbre_jitter,
            gain_jitter_db=event.gain_jitter_db,
            variation=event.variation,
            seed=event.seed,
        )
        return ensure_stereo(reg.get("dsp").generate(fb_event, sr=sr, event_index=event_index))
