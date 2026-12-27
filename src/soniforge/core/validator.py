"""Strict Zero-Slacking preflight validator, anti-beep / anti-machine-gun / acoustic guards, and JSON Schema export."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..mix.mastering import MASTERING_PRESETS
from ..providers.base import default_registry
from ..soundscape.generator import SOUNDSCAPE_ALIASES, SOUNDSCAPE_PRESETS
from ..spatial.acoustics import ROOM_PRESETS
from ..synth.composer import BANNED_RAW_GENERATORS, VALID_LAYER_GENERATORS, VALID_LAYER_ROLES
from ..synth.registry import SFX_PRESETS
from ..voice.processor import VOICE_FX_PRESETS
from .config import load_manifest, parse_scene_audio, parse_sequence_audio, parse_sfx_recipe
from .envelopes import EASING_PRESETS, KeyframeTrack
from .types import SFXEventSpec, SoniForgeError, ValidationReport

_SCENE_TOP_KEYS = {
    "duration", "sample_rate", "channels", "soundscape", "soundscape_spans",
    "room", "room_preset", "dialogue", "foley", "sfx", "cinema_fx",
    "bus_gains_db", "bus_reverb_sends", "mastering", "export_stems_dir",
    "allow_dry_scene", "metadata",
}

_SFX_TOP_KEYS = {
    "name", "duration", "sample_rate", "channels", "layers", "room_preset", "room_mix",
    "normalize_peak_dbfs", "seed", "variation", "variations", "pitch_jitter_st",
    "timbre_jitter", "gain_jitter_db", "sfx", "params", "provider", "prompt",
    "fallback_sfx", "strict_provider",
}

_SEQ_TOP_KEYS = {
    "scenes", "soundscape_spans", "room", "room_preset", "mastering",
    "sample_rate", "channels", "export_stems_dir",
}

_EVENT_KEYS = {
    "at", "start_s", "bus", "sfx", "sample", "path", "recipe", "layers",
    "provider", "prompt", "fallback_sfx", "strict_provider", "duration", "params",
    "gain_db", "pan", "distance_m", "doppler_mps", "room_send", "pitch_semitones",
    "pitch_jitter_st", "timbre_jitter", "gain_jitter_db", "variation", "seed",
    "fade_in_ms", "fade_out_ms", "keyframes", "label",
}

_LAYER_KEYS = {
    "role", "generator", "delay_ms", "duration_s", "gain_db", "pan",
    "params", "envelope", "filter", "saturation", "sample",
}

_DIALOGUE_KEYS = {
    "path", "sample", "at", "start_s", "gain_db", "pan", "distance_m",
    "voice_fx", "room_send", "fade_in_ms", "fade_out_ms", "speaker",
}

_MASTERING_KEYS = {
    "preset", "target_lufs", "true_peak_dbtp", "loudnorm_mode", "soft_knee_compressor",
    "duck_dialogue_db", "duck_cinema_fx_db", "auto_level_transients",
    "dynamic_jump_warn_db", "output_format", "bitrate", "skip_loudnorm",
}


def _check_unknown_keys(mapping: dict[str, Any], allowed: set[str], context: str, warnings: list[str]) -> None:
    for k in mapping:
        if k not in allowed:
            close = difflib.get_close_matches(k, sorted(allowed), n=2)
            hint = f" (did you mean {close}?)" if close else ""
            warnings.append(f"Unknown key '{k}' in {context}{hint}")


def _detect_kind(data: dict[str, Any]) -> str:
    if "scenes" in data:
        return "sequence"
    if "layers" in data and "foley" not in data and "dialogue" not in data and "soundscape" not in data:
        return "sfx"
    if "duration" in data and any(k in data for k in ("foley", "sfx", "cinema_fx", "dialogue", "soundscape", "soundscape_spans", "room", "room_preset")):
        return "scene"
    if "sfx" in data and isinstance(data["sfx"], str):
        return "sfx"
    return "scene"


def _validate_layers(layers_raw: list[Any], context: str, check_assets: bool, errors: list[str], warnings: list[str]) -> None:
    if not layers_raw:
        errors.append(f"{context}: custom recipe must define at least 2 acoustic layers (Transient + Body/Tail)")
        return
    roles: set[str] = set()
    for idx, lr in enumerate(layers_raw):
        if not isinstance(lr, dict):
            errors.append(f"{context}.layers[{idx}]: layer must be a mapping")
            continue
        _check_unknown_keys(lr, _LAYER_KEYS, f"{context}.layers[{idx}]", warnings)
        role = str(lr.get("role", "body")).strip().lower()
        gen = str(lr.get("generator", "modal")).strip().lower()
        roles.add(role)
        if role not in VALID_LAYER_ROLES:
            warnings.append(f"{context}.layers[{idx}]: unknown role '{role}' (expected {sorted(VALID_LAYER_ROLES)})")
        if gen in BANNED_RAW_GENERATORS:
            errors.append(
                f"{context}.layers[{idx}]: BANNED single-oscillator generator '{gen}'! "
                "Use physical generators (modal, noise_band, granular, pitch_drop, karplus, fm_metal, sub_sweep, sample)."
            )
        elif gen not in VALID_LAYER_GENERATORS:
            errors.append(
                f"{context}.layers[{idx}]: unknown generator '{gen}' (expected {sorted(VALID_LAYER_GENERATORS)})"
            )
        if gen == "sample" and check_assets:
            sp = lr.get("sample") or (lr.get("params") or {}).get("path")
            if not sp:
                errors.append(f"{context}.layers[{idx}]: generator='sample' requires 'sample' path")
            elif not Path(str(sp)).exists():
                errors.append(f"{context}.layers[{idx}]: missing sample file '{sp}'")

    # Anti-slacking multi-layer richness rule
    if len(layers_raw) < 2:
        warnings.append(
            f"{context}: custom SFX recipe has only {len(layers_raw)} layer — "
            "cinematic SFX MUST combine at least 2 layers (e.g., transient + body + tail) to avoid flat synthetic sound!"
        )
    elif len(roles) < 2:
        warnings.append(
            f"{context}: all recipe layers share the same role {sorted(roles)} — "
            "assign distinct acoustic roles (transient, body, tail, sub, texture)."
        )


def _check_machine_gun_repeats(events: list[SFXEventSpec], warnings: list[str]) -> None:
    """Detect >=3 triggers of the same SFX preset/sample within a 4-second window lacking variation."""
    groups: dict[str, list[SFXEventSpec]] = {}
    for ev in events:
        key = ev.sfx or ev.sample
        if key:
            groups.setdefault(key, []).append(ev)

    for key, evs in groups.items():
        if len(evs) < 3:
            continue
        ordered = sorted(evs, key=lambda e: e.at)
        for i in range(len(ordered) - 2):
            window = [ordered[i], ordered[i + 1], ordered[i + 2]]
            if window[-1].at - window[0].at > 4.0:
                continue
            # Check if round-robin variation, distinct seeds, or jitter is applied
            variations = {e.variation for e in window if e.variation is not None}
            seeds = {e.seed for e in window if e.seed is not None}
            has_jitter = all(
                (e.pitch_jitter_st >= 0.25 or e.timbre_jitter >= 0.04 or e.gain_jitter_db >= 0.5)
                for e in window
            )
            if len(variations) < 2 and len(seeds) < 2 and not has_jitter:
                warnings.append(
                    f"Machine-gun repeat detected for '{key}' at {[round(e.at, 2) for e in window]}s with ZERO variation! "
                    "Assign distinct round-robin 'variation:' indices (0, 1, 2...) or 'pitch_jitter_st >= 0.35' to avoid robotic repetition."
                )
                break


def validate_manifest(
    manifest: str | Path | dict[str, Any],
    kind: str = "auto",
    base_dir: Path | None = None,
    check_assets: bool = True,
) -> ValidationReport:
    """
    Strictly validate a SoniForge sfx, scene, or sequence manifest before rendering:
      - Checks unknown keys with close-match typo hints
      - Validates all preset names (64 SFX, 12 Soundscapes, 10 Rooms, 8 Voice FX, 4 Mastering)
      - Enforces Anti-Beep (bans raw single-oscillator generators and 1-layer custom recipes)
      - Enforces Anti-Machine-Gun (catches >=3 identical unvaried Foley/SFX hits)
      - Enforces Anti-Dry-Void (warns on >=2s dramatic scenes missing BOTH soundscape and room acoustics)
      - Enforces Dialogue Clarity (warns if dialogue overlaps ambience/cinema_fx with ducking disabled)
    """
    if isinstance(manifest, (str, Path)):
        mpath = Path(manifest)
        data = load_manifest(mpath)
        if base_dir is None:
            base_dir = mpath.parent
    else:
        data = manifest

    resolved_kind = _detect_kind(data) if kind == "auto" else kind.strip().lower()
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}
    valid_providers = set(default_registry().list_providers())

    if resolved_kind == "sfx":
        _check_unknown_keys(data, _SFX_TOP_KEYS, "sfx", warnings)
        try:
            spec = parse_sfx_recipe(data, base_dir=base_dir)
            stats["name"] = spec.name
            stats["layers"] = len(spec.layers)
            stats["variations"] = spec.variations
        except SoniForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)

        if spec.provider not in valid_providers:
            errors.append(f"sfx.provider: unknown provider '{spec.provider}' (available: {sorted(valid_providers)})")
        if spec.room_preset and spec.room_preset.strip().lower() not in ROOM_PRESETS:
            errors.append(f"sfx.room_preset: unknown room '{spec.room_preset}' (available: {sorted(ROOM_PRESETS)})")
        if spec.sfx:
            if spec.sfx.strip().lower() not in SFX_PRESETS:
                close = difflib.get_close_matches(spec.sfx.strip().lower(), sorted(SFX_PRESETS), n=3)
                errors.append(f"sfx.sfx: unknown preset '{spec.sfx}' (close matches: {close})")
        elif spec.layers:
            _validate_layers(data.get("layers") or [], "sfx", check_assets, errors, warnings)
        elif spec.provider == "dsp":
            errors.append("SFX manifest with provider='dsp' requires either 'sfx' preset name or 'layers' list")

    elif resolved_kind == "scene":
        _check_unknown_keys(data, _SCENE_TOP_KEYS, "scene", warnings)
        if isinstance(data.get("mastering"), dict):
            _check_unknown_keys(data["mastering"], _MASTERING_KEYS, "mastering", warnings)
        try:
            cfg = parse_scene_audio(data, base_dir=base_dir)
            stats["duration_s"] = cfg.duration
            stats["sample_rate"] = cfg.sample_rate
            stats["channels"] = cfg.channels
            stats["dialogue_count"] = len(cfg.dialogue)
            stats["foley_count"] = len(cfg.foley)
            stats["sfx_count"] = len(cfg.sfx)
            stats["cinema_fx_count"] = len(cfg.cinema_fx)
            stats["soundscape_spans"] = len(cfg.soundscape_spans)
        except SoniForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)

        # Validate mastering preset
        if cfg.mastering.preset not in MASTERING_PRESETS:
            errors.append(f"mastering.preset: unknown '{cfg.mastering.preset}' (available: {sorted(MASTERING_PRESETS)})")

        # Validate room preset
        if cfg.room.preset not in ROOM_PRESETS:
            close = difflib.get_close_matches(cfg.room.preset, sorted(ROOM_PRESETS), n=2)
            errors.append(f"room.preset: unknown room '{cfg.room.preset}' (close: {close}; available: {sorted(ROOM_PRESETS)})")

        # Validate soundscapes
        valid_sc = set(SOUNDSCAPE_PRESETS) | set(SOUNDSCAPE_ALIASES)
        for idx, sp in enumerate(cfg.soundscape_spans):
            if sp.kind not in valid_sc:
                close = difflib.get_close_matches(sp.kind, sorted(SOUNDSCAPE_PRESETS), n=2)
                errors.append(f"soundscape_spans[{idx}].kind: unknown soundscape '{sp.kind}' (close: {close})")
            if sp.end is not None and sp.end <= sp.start:
                errors.append(f"soundscape_spans[{idx}]: end ({sp.end}) must be > start ({sp.start})")

        # Validate dialogue tracks
        for idx, d_raw in enumerate(data.get("dialogue") or []):
            if isinstance(d_raw, dict):
                _check_unknown_keys(d_raw, _DIALOGUE_KEYS, f"dialogue[{idx}]", warnings)
        for idx, d in enumerate(cfg.dialogue):
            if check_assets and not Path(d.path).exists():
                errors.append(f"dialogue[{idx}]: missing audio file '{d.path}'")
            vfx_name = d.voice_fx.get("preset", "voice_clean") if isinstance(d.voice_fx, dict) else str(d.voice_fx)
            if vfx_name.strip().lower() not in VOICE_FX_PRESETS:
                errors.append(f"dialogue[{idx}].voice_fx: unknown '{vfx_name}' (available: {list(VOICE_FX_PRESETS)})")
            if d.at < -1e-6 or d.at > cfg.duration:
                warnings.append(f"dialogue[{idx}]: start timestamp at={d.at:.2f}s outside [0, {cfg.duration:.2f}s]")

        # Validate all timed events across foley / sfx / cinema_fx
        raw_buckets = [
            ("foley", data.get("foley") or [], cfg.foley),
            ("sfx", data.get("sfx") or [], cfg.sfx),
            ("cinema_fx", data.get("cinema_fx") or [], cfg.cinema_fx),
        ]
        all_events: list[SFXEventSpec] = []
        for bname, raws, parsed_list in raw_buckets:
            for idx, r_ev in enumerate(raws):
                if isinstance(r_ev, dict):
                    _check_unknown_keys(r_ev, _EVENT_KEYS, f"{bname}[{idx}]", warnings)
                    if r_ev.get("layers"):
                        _validate_layers(r_ev["layers"], f"{bname}[{idx}]", check_assets, errors, warnings)
            for idx, ev in enumerate(parsed_list):
                all_events.append(ev)
                if ev.provider not in valid_providers:
                    errors.append(f"{bname}[{idx}].provider: unknown provider '{ev.provider}'")
                if ev.sfx and ev.sfx not in SFX_PRESETS:
                    close = difflib.get_close_matches(ev.sfx, sorted(SFX_PRESETS), n=3)
                    errors.append(f"{bname}[{idx}].sfx: unknown preset '{ev.sfx}' (did you mean {close}?)")
                if ev.fallback_sfx and ev.fallback_sfx not in SFX_PRESETS:
                    errors.append(f"{bname}[{idx}].fallback_sfx: unknown preset '{ev.fallback_sfx}'")
                if ev.provider == "sample" or (ev.sample and not ev.sfx and not ev.layers and not ev.recipe):
                    if not ev.sample:
                        errors.append(f"{bname}[{idx}]: missing 'sample' file path")
                    elif check_assets and not Path(ev.sample).exists():
                        errors.append(f"{bname}[{idx}]: missing sample file '{ev.sample}'")
                elif ev.provider == "dsp" and not ev.sfx and not ev.layers and not ev.recipe:
                    errors.append(f"{bname}[{idx}]: DSP event must define 'sfx', 'layers', or 'recipe'")
                if ev.at < -1e-6 or ev.at > cfg.duration + 0.05:
                    warnings.append(f"{bname}[{idx}]: event at={ev.at:.2f}s is outside [0, {cfg.duration:.2f}s]")
                if ev.keyframes:
                    for ch_k, kf_list in ev.keyframes.items():
                        try:
                            tr = KeyframeTrack(kf_list)
                            if tr.has_trailing_ease:
                                warnings.append(f"{bname}[{idx}].keyframes.{ch_k}: trailing 'ease' on last keyframe has no effect")
                        except SoniForgeError as exc:
                            errors.append(f"{bname}[{idx}].keyframes.{ch_k}: {exc}")

        # Anti-Machine-Gun check across all scene events
        _check_machine_gun_repeats(all_events, warnings)

        # Anti-Dry-Void check for dramatic scenes >= 2.0s
        has_active_content = bool(all_events or cfg.dialogue)
        has_soundscape = bool(cfg.soundscape_spans)
        has_room = cfg.room.preset != "studio_dry" and cfg.room.wet_mix > 0.02
        if not cfg.allow_dry_scene and cfg.duration >= 2.0 and has_active_content and not has_soundscape and not has_room:
            warnings.append(
                f"Dry acoustic void detected ({cfg.duration:.1f}s scene has neither 'soundscape' nor non-dry 'room' acoustics)! "
                "Add a matching 'soundscape:' bed and/or 'room:' preset (or set allow_dry_scene: true only for isolated Foley)."
            )

        # Dialogue Clarity / Sidechain Ducking Gate
        if cfg.dialogue and (has_soundscape or cfg.cinema_fx) and cfg.mastering.duck_dialogue_db > -0.5:
            warnings.append(
                "Dialogue coexists with soundscape/cinema_fx while mastering.duck_dialogue_db > -0.5 dB — "
                "enable sidechain ducking (e.g. duck_dialogue_db: -5.5) so speech stays intelligible!"
            )

    elif resolved_kind == "sequence":
        _check_unknown_keys(data, _SEQ_TOP_KEYS, "sequence", warnings)
        try:
            scfg = parse_sequence_audio(data, base_dir=base_dir)
            stats["scenes"] = len(scfg.scenes)
        except SoniForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)
        for idx, sc in enumerate(scfg.scenes):
            if check_assets:
                if sc.get("manifest") and not Path(sc["manifest"]).exists():
                    errors.append(f"scenes[{idx}].manifest: missing '{sc['manifest']}'")
                if sc.get("audio") and not Path(sc["audio"]).exists():
                    errors.append(f"scenes[{idx}].audio: missing '{sc['audio']}'")
    else:
        errors.append(f"Unsupported manifest kind '{resolved_kind}'. Expected: sfx | scene | sequence")

    status = "fail" if errors else ("warn" if warnings else "pass")
    return ValidationReport(kind=resolved_kind, status=status, errors=errors, warnings=warnings, stats=stats)


def export_json_schema(kind: str) -> dict[str, Any]:
    """Return a concise, machine-readable JSON Schema describing a SoniForge v1.0 manifest."""
    k = kind.strip().lower()
    if k == "sfx":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "SoniForge v1.0 SFX / Custom Recipe Manifest",
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "sfx": {"type": "string", "enum": sorted(SFX_PRESETS)},
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "sample_rate": {"type": "integer", "default": 48000},
                "channels": {"type": "integer", "enum": [1, 2], "default": 2},
                "room_preset": {"type": "string", "enum": sorted(ROOM_PRESETS)},
                "variations": {"type": "integer", "minimum": 1, "default": 1},
                "provider": {"type": "string", "enum": sorted(default_registry().list_providers())},
                "layers": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "enum": sorted(VALID_LAYER_ROLES)},
                            "generator": {"type": "string", "enum": sorted(VALID_LAYER_GENERATORS)},
                            "delay_ms": {"type": "number"},
                            "duration_s": {"type": "number"},
                            "gain_db": {"type": "number"},
                            "pan": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                            "params": {"type": "object"},
                            "envelope": {"type": "object"},
                            "filter": {"type": "object"},
                            "saturation": {"type": "number"},
                        },
                    },
                },
            },
        }
    if k == "scene":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "SoniForge v1.0 Scene Audio Manifest",
            "type": "object",
            "required": ["duration"],
            "properties": {
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "sample_rate": {"type": "integer", "default": 48000},
                "channels": {"type": "integer", "enum": [1, 2], "default": 2},
                "soundscape": {"oneOf": [{"type": "string", "enum": sorted(SOUNDSCAPE_PRESETS)}, {"type": "object"}]},
                "soundscape_spans": {"type": "array", "items": {"type": "object"}},
                "room": {"oneOf": [{"type": "string", "enum": sorted(ROOM_PRESETS)}, {"type": "object"}]},
                "dialogue": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_DIALOGUE_KEYS)}}},
                "foley": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_EVENT_KEYS)}}},
                "sfx": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_EVENT_KEYS)}}},
                "cinema_fx": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_EVENT_KEYS)}}},
                "mastering": {
                    "type": "object",
                    "properties": {
                        "preset": {"type": "string", "enum": sorted(MASTERING_PRESETS)},
                        "target_lufs": {"type": "number"},
                        "true_peak_dbtp": {"type": "number"},
                        "loudnorm_mode": {"type": "string", "enum": ["two_pass", "single_pass", "off"]},
                        "duck_dialogue_db": {"type": "number", "default": -5.5},
                        "output_format": {"type": "string", "enum": ["wav16", "wav24", "wav32f", "flac", "aac", "mp3", "ogg"]},
                    },
                },
                "export_stems_dir": {"type": "string"},
                "easing_presets": {"type": "array", "enum": [list(EASING_PRESETS)]},
            },
        }
    if k == "sequence":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "SoniForge v1.0 Sequence Audio Manifest",
            "type": "object",
            "required": ["scenes"],
            "properties": {
                "scenes": {"type": "array", "items": {"type": "object"}},
                "soundscape_spans": {"type": "array", "items": {"type": "object"}},
                "room": {"oneOf": [{"type": "string", "enum": sorted(ROOM_PRESETS)}, {"type": "object"}]},
                "mastering": {"type": "object"},
                "sample_rate": {"type": "integer", "default": 48000},
                "channels": {"type": "integer", "enum": [1, 2], "default": 2},
            },
        }
    raise SoniForgeError(f"Unknown schema kind '{kind}'. Expected: sfx | scene | sequence")
