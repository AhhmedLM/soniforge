"""Pluggable audio provider layer: offline DSP (default), external samples, optional ElevenLabs, and custom command/HTTP hooks."""

from .base import (
    BaseAudioProvider,
    ProviderRegistry,
    default_registry,
    resolve_event_audio,
)

__all__ = [
    "BaseAudioProvider",
    "ProviderRegistry",
    "default_registry",
    "resolve_event_audio",
]
