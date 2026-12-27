"""SoniForge v1.0 — Headless AI-native Cinematic SFX, Foley, Soundscape, 3D Acoustics, Voice FX & Mastering Engine."""

__version__ = "1.0.0"

from .bridge.cineforge_sync import spot_from_cineforge, spot_from_pose_map, spot_from_shot
from .core.audio_io import (
    assert_finite_audio,
    db_to_linear,
    ensure_stereo,
    linear_to_db,
    load_audio,
    resample_audio,
    write_audio,
    write_wav_pcm16,
    write_wav_pcm24,
)
from .core.config import (
    dump_manifest,
    load_manifest,
    parse_scene_audio,
    parse_sequence_audio,
    parse_sfx_recipe,
)
from .core.envelopes import EASING_PRESETS, KeyframeTrack, adsr_envelope, cubic_bezier, ease_value
from .core.types import (
    AssetError,
    AudioQAReport,
    CustomRecipeSpec,
    DialogueTrackSpec,
    MasteringConfig,
    ProviderError,
    RecipeLayerSpec,
    RenderError,
    RenderSceneResult,
    RoomConfig,
    SceneAudioConfig,
    SequenceAudioConfig,
    SFXEventSpec,
    SoniForgeError,
    SoundscapeSpanSpec,
    ValidationError,
    ValidationReport,
)
from .core.validator import export_json_schema, validate_manifest
from .mix.dynamics import (
    apply_sidechain_ducking,
    apply_soft_knee_compressor,
    apply_true_peak_limiter,
)
from .mix.mastering import MASTERING_PRESETS, master_audio_file, resolve_mastering_targets
from .mix.mixer import MixResult, mix_scene_buses
from .pipeline import render_scene, render_sequence, render_sfx
from .providers.base import (
    BaseAudioProvider,
    ProviderRegistry,
    default_registry,
    resolve_event_audio,
)
from .qa.metrics import analyze_audio_array, measure_integrated_lufs
from .qa.visualizer import inspect_audio, render_audio_qa_sheet
from .soundscape.generator import (
    SOUNDSCAPE_PRESETS,
    generate_soundscape_spans,
    synthesize_soundscape,
)
from .spatial.acoustics import ROOM_PRESETS, apply_room_reverb, generate_room_ir
from .spatial.panner import apply_distance_attenuation, apply_doppler, spatialize_stereo
from .synth.composer import synthesize_custom_recipe
from .synth.registry import (
    SFX_CATEGORIES,
    SFX_PRESETS,
    get_sfx_info,
    list_sfx_presets,
    synthesize_sfx,
)
from .voice.processor import VOICE_FX_PRESETS, process_voice

__all__ = [
    "EASING_PRESETS",
    "MASTERING_PRESETS",
    "ROOM_PRESETS",
    "SFX_CATEGORIES",
    "SFX_PRESETS",
    "SOUNDSCAPE_PRESETS",
    "VOICE_FX_PRESETS",
    "AssetError",
    "AudioQAReport",
    "BaseAudioProvider",
    "CustomRecipeSpec",
    "DialogueTrackSpec",
    "KeyframeTrack",
    "MasteringConfig",
    "MixResult",
    "ProviderError",
    "ProviderRegistry",
    "RecipeLayerSpec",
    "RenderError",
    "RenderSceneResult",
    "RoomConfig",
    "SFXEventSpec",
    "SceneAudioConfig",
    "SequenceAudioConfig",
    "SoniForgeError",
    "SoundscapeSpanSpec",
    "ValidationError",
    "ValidationReport",
    "__version__",
    "adsr_envelope",
    "analyze_audio_array",
    "apply_distance_attenuation",
    "apply_doppler",
    "apply_room_reverb",
    "apply_sidechain_ducking",
    "apply_soft_knee_compressor",
    "apply_true_peak_limiter",
    "assert_finite_audio",
    "cubic_bezier",
    "db_to_linear",
    "default_registry",
    "dump_manifest",
    "ease_value",
    "ensure_stereo",
    "export_json_schema",
    "generate_room_ir",
    "generate_soundscape_spans",
    "get_sfx_info",
    "inspect_audio",
    "linear_to_db",
    "list_sfx_presets",
    "load_audio",
    "load_manifest",
    "master_audio_file",
    "measure_integrated_lufs",
    "mix_scene_buses",
    "parse_scene_audio",
    "parse_sequence_audio",
    "parse_sfx_recipe",
    "process_voice",
    "render_audio_qa_sheet",
    "render_scene",
    "render_sequence",
    "render_sfx",
    "resample_audio",
    "resolve_event_audio",
    "resolve_mastering_targets",
    "spatialize_stereo",
    "spot_from_cineforge",
    "spot_from_pose_map",
    "spot_from_shot",
    "synthesize_custom_recipe",
    "synthesize_sfx",
    "synthesize_soundscape",
    "validate_manifest",
    "write_audio",
    "write_wav_pcm16",
    "write_wav_pcm24",
]
