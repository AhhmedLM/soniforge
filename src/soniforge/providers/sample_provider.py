"""External audio sample loader provider with pitch-shift, jitter, and slice support."""

from __future__ import annotations

import numpy as np

from ..core.audio_io import db_to_linear, load_audio
from ..core.types import SFXEventSpec, ValidationError
from ..synth.primitives import pitch_shift_clip
from .base import BaseAudioProvider


class SampleProvider(BaseAudioProvider):
    """Loads external WAV/FLAC/MP3/AAC samples with optional slice, pitch, and jitter."""

    name = "sample"

    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        if not event.sample:
            raise ValidationError(f"Sample event #{event_index} requires 'sample' file path")
        clip, _ = load_audio(event.sample, target_sr=sr, channels=2)

        # Optional slice trim
        start_trim = float(event.params.get("trim_start_s", 0.0))
        if start_trim > 0.0:
            i0 = min(clip.shape[0], int(round(start_trim * sr)))
            clip = clip[i0:]
        if event.duration is not None and event.duration > 0.0:
            max_n = int(round(float(event.duration) * sr))
            clip = clip[:max_n]

        seed = int(event.seed if event.seed is not None else 9001) + event_index * 131 + int(event.variation or 0) * 7919
        rng = np.random.RandomState(seed & 0x7FFFFFFF)

        pitch_st = float(event.pitch_semitones)
        if event.pitch_jitter_st > 0.0:
            pitch_st += float(rng.uniform(-event.pitch_jitter_st, event.pitch_jitter_st))
        if abs(pitch_st) > 1e-3:
            clip = pitch_shift_clip(clip, pitch_st)

        if event.gain_jitter_db > 0.0:
            clip = clip * db_to_linear(float(rng.uniform(-event.gain_jitter_db, event.gain_jitter_db)))

        return clip.astype(np.float32)
