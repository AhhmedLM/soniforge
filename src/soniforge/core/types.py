"""Typed configuration dataclasses and custom errors for SoniForge v1.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class SoniForgeError(Exception):
    """Base exception for all SoniForge errors."""


class ValidationError(SoniForgeError):
    """Raised when a manifest, recipe, preset, or audio parameter fails validation."""


class AssetError(SoniForgeError):
    """Raised when an input audio sample, dialogue file, or reference asset is missing or malformed."""


class RenderError(SoniForgeError):
    """Raised when audio synthesis, convolution, mixing, or FFmpeg encoding fails."""


class ProviderError(SoniForgeError):
    """Raised when an external or AI audio provider fails and fallback is disabled."""


@dataclass
class RecipeLayerSpec:
    """Single acoustic layer inside a custom multi-layer YAML SFX recipe."""

    role: str = "body"  # transient | body | tail | sub | texture
    generator: str = "modal"  # modal | noise_band | granular | pitch_drop | karplus | fm_metal | sub_sweep | sample
    delay_ms: float = 0.0
    duration_s: float = 0.35
    gain_db: float = 0.0
    pan: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    envelope: dict[str, Any] = field(default_factory=dict)
    filter: dict[str, Any] = field(default_factory=dict)
    saturation: float = 0.0
    sample: str | None = None


@dataclass
class CustomRecipeSpec:
    """Custom multi-layer SFX recipe authored declaratively in YAML/JSON."""

    name: str = "custom_sfx"
    duration: float | None = None
    sample_rate: int = 48000
    channels: int = 2
    layers: list[RecipeLayerSpec] = field(default_factory=list)
    room_preset: str | None = None
    room_mix: float = 0.0
    normalize_peak_dbfs: float = -1.5
    seed: int = 2026
    variation: int = 0
    variations: int = 1
    pitch_jitter_st: float = 0.0
    timbre_jitter: float = 0.0
    gain_jitter_db: float = 0.0
    sfx: str | None = None  # optional base preset when manifest wraps a built-in preset
    params: dict[str, Any] = field(default_factory=dict)
    provider: str = "dsp"
    prompt: str | None = None
    fallback_sfx: str | None = None
    strict_provider: bool = False


@dataclass
class SFXEventSpec:
    """Single timed Foley, SFX, or CinemaFX event placed on a scene timeline."""

    at: float = 0.0
    bus: str = "sfx"  # foley | sfx | cinema_fx
    sfx: str | None = None  # built-in preset name
    sample: str | None = None  # external audio file path
    recipe: CustomRecipeSpec | None = None
    layers: list[RecipeLayerSpec] = field(default_factory=list)
    provider: str = "dsp"  # dsp | sample | elevenlabs | command | http
    prompt: str | None = None
    fallback_sfx: str | None = None
    strict_provider: bool = False
    duration: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    gain_db: float = 0.0
    pan: float = 0.0  # -1.0 (left) .. +1.0 (right)
    distance_m: float = 1.5
    doppler_mps: float = 0.0
    room_send: float | None = None  # overrides bus default send if set
    pitch_semitones: float = 0.0
    pitch_jitter_st: float = 0.0
    timbre_jitter: float = 0.0
    gain_jitter_db: float = 0.0
    variation: int | None = None
    seed: int | None = None
    fade_in_ms: float = 2.0
    fade_out_ms: float = 6.0
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    label: str | None = None


@dataclass
class DialogueTrackSpec:
    """Timed dialogue / voiceover stem with optional voice FX chain and room matching."""

    path: str
    at: float = 0.0
    gain_db: float = 0.0
    pan: float = 0.0
    distance_m: float = 1.2
    voice_fx: str | dict[str, Any] = "voice_clean"
    room_send: float | None = None
    fade_in_ms: float = 4.0
    fade_out_ms: float = 8.0
    speaker: str | None = None


@dataclass
class SoundscapeSpanSpec:
    """Timed multi-layer ambient environment span."""

    kind: str
    start: float = 0.0
    end: float | None = None
    gain_db: float = -14.0
    density: float = 1.0
    brightness: float = 0.5
    stereo_width: float = 1.0
    crossfade_s: float = 0.5
    seed: int = 2026
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoomConfig:
    """Physical room impulse response and acoustic environment configuration."""

    preset: str = "studio_dry"
    wet_mix: float = 0.25
    predelay_ms: float | None = None
    decay_scale: float = 1.0
    damping: float = 0.5
    stereo_width: float = 1.0
    seed: int = 404


@dataclass
class MasteringConfig:
    """Broadcast & cinema mastering targets, bus glue, and output encoding."""

    preset: str = "cinema_stream"  # cinema_stream (-16) | youtube_web (-14) | broadcast_ebu (-23) | cinema_theatrical (-24)
    target_lufs: float | None = None
    true_peak_dbtp: float | None = None
    loudnorm_mode: str = "two_pass"  # two_pass | single_pass | off
    soft_knee_compressor: dict[str, Any] = field(default_factory=dict)
    duck_dialogue_db: float = -5.5
    duck_cinema_fx_db: float = -3.5
    auto_level_transients: bool = False
    dynamic_jump_warn_db: float = 22.0
    output_format: str = "wav16"  # wav16 | wav24 | wav32f | flac | aac | mp3
    bitrate: str = "192k"
    skip_loudnorm: bool = False


@dataclass
class SceneAudioConfig:
    """Complete SoniForge scene sound-design manifest."""

    duration: float
    sample_rate: int = 48000
    channels: int = 2
    soundscape: str | dict[str, Any] | None = None
    soundscape_spans: list[SoundscapeSpanSpec] = field(default_factory=list)
    room: RoomConfig = field(default_factory=RoomConfig)
    dialogue: list[DialogueTrackSpec] = field(default_factory=list)
    foley: list[SFXEventSpec] = field(default_factory=list)
    sfx: list[SFXEventSpec] = field(default_factory=list)
    cinema_fx: list[SFXEventSpec] = field(default_factory=list)
    bus_gains_db: dict[str, float] = field(
        default_factory=lambda: {
            "dialogue": 0.0,
            "foley": -1.5,
            "sfx": -1.0,
            "cinema_fx": -2.0,
            "ambience": 0.0,
        }
    )
    bus_reverb_sends: dict[str, float] = field(
        default_factory=lambda: {
            "dialogue": 0.14,
            "foley": 0.30,
            "sfx": 0.25,
            "cinema_fx": 0.20,
            "ambience": 0.0,
        }
    )
    mastering: MasteringConfig = field(default_factory=MasteringConfig)
    export_stems_dir: str | None = None
    allow_dry_scene: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.duration <= 0:
            raise ValidationError(f"Scene duration must be > 0, got {self.duration}")
        if self.sample_rate < 8000 or self.sample_rate > 192000:
            raise ValidationError(f"sample_rate must be in [8000, 192000], got {self.sample_rate}")
        if self.channels not in (1, 2):
            raise ValidationError(f"channels must be 1 or 2, got {self.channels}")


@dataclass
class SequenceAudioConfig:
    """Multi-scene film audio assembly manifest with continuous soundscapes and single mastering."""

    scenes: list[dict[str, Any]] = field(default_factory=list)
    soundscape_spans: list[SoundscapeSpanSpec] = field(default_factory=list)
    room: RoomConfig | None = None
    mastering: MasteringConfig = field(default_factory=MasteringConfig)
    sample_rate: int = 48000
    channels: int = 2
    export_stems_dir: str | None = None


@dataclass
class ValidationReport:
    """Structured preflight validation result for AI agents."""

    kind: str
    status: str  # pass | warn | fail
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioQAReport:
    """Structured quantitative and visual audio QA diagnostics report."""

    audio_path: str
    qa_sheet_path: str | None
    status: str  # pass | warn | fail
    sample_rate: int
    channels: int
    duration_s: float
    peak_dbfs: float
    true_peak_dbtp: float
    rms_dbfs: float
    integrated_lufs: float
    crest_db: float
    max_dynamic_jump_db: float
    clipped_samples: int
    phase_correlation: float
    silence_ratio: float
    is_silent: bool
    has_nan_or_inf: bool
    spectral_balance: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class RenderSceneResult:
    """Structured result returned by render_scene."""

    output_path: str
    duration_s: float
    sample_rate: int
    channels: int
    event_count: int
    stem_paths: dict[str, str] = field(default_factory=dict)
    qa_report: AudioQAReport | None = None
