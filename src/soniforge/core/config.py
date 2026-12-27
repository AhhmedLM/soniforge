"""YAML and JSON manifest loading, path resolution, and dataclass hydration for SoniForge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .types import (
    CustomRecipeSpec,
    DialogueTrackSpec,
    MasteringConfig,
    RecipeLayerSpec,
    RoomConfig,
    SceneAudioConfig,
    SequenceAudioConfig,
    SFXEventSpec,
    SoundscapeSpanSpec,
    ValidationError,
)


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON manifest dictionary from disk."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Manifest file does not exist: {p}")
    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except Exception as exc:
        raise ValidationError(f"Failed to parse manifest {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Manifest root must be a mapping/object in {p}")
    return data


def dump_manifest(path: str | Path, data: dict[str, Any]) -> Path:
    """Write a dictionary to JSON or YAML based on file extension."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def resolve_path(value: str | None, base_dir: Path | None) -> str | None:
    """Resolve relative asset paths against the manifest directory."""
    if value is None:
        return None
    p = Path(value)
    if p.is_absolute() or base_dir is None:
        return str(p)
    return str((base_dir / p).resolve())


def parse_recipe_layer(raw: dict[str, Any], base_dir: Path | None = None) -> RecipeLayerSpec:
    """Hydrate a single RecipeLayerSpec from a raw dict."""
    if not isinstance(raw, dict):
        raise ValidationError(f"Recipe layer must be a mapping, got {raw!r}")
    return RecipeLayerSpec(
        role=str(raw.get("role", "body")).strip().lower(),
        generator=str(raw.get("generator", "modal")).strip().lower(),
        delay_ms=float(raw.get("delay_ms", 0.0)),
        duration_s=float(raw.get("duration_s", 0.35)),
        gain_db=float(raw.get("gain_db", 0.0)),
        pan=float(raw.get("pan", 0.0)),
        params=dict(raw.get("params", {}) or {}),
        envelope=dict(raw.get("envelope", {}) or {}),
        filter=dict(raw.get("filter", {}) or {}),
        saturation=float(raw.get("saturation", 0.0)),
        sample=resolve_path(raw.get("sample"), base_dir),
    )


def parse_sfx_recipe(data: dict[str, Any], base_dir: Path | None = None) -> CustomRecipeSpec:
    """Hydrate a single SFX / CustomRecipeSpec manifest."""
    layers = [parse_recipe_layer(item, base_dir=base_dir) for item in (data.get("layers") or [])]
    dur_raw = data.get("duration")
    return CustomRecipeSpec(
        name=str(data.get("name", data.get("sfx", "custom_sfx"))),
        duration=float(dur_raw) if dur_raw is not None else None,
        sample_rate=int(data.get("sample_rate", 48000)),
        channels=int(data.get("channels", 2)),
        layers=layers,
        room_preset=data.get("room_preset"),
        room_mix=float(data.get("room_mix", 0.0 if not data.get("room_preset") else 0.22)),
        normalize_peak_dbfs=float(data.get("normalize_peak_dbfs", -1.5)),
        seed=int(data.get("seed", 2026)),
        variation=int(data.get("variation", 0)),
        variations=int(data.get("variations", 1)),
        pitch_jitter_st=float(data.get("pitch_jitter_st", 0.0)),
        timbre_jitter=float(data.get("timbre_jitter", 0.0)),
        gain_jitter_db=float(data.get("gain_jitter_db", 0.0)),
        sfx=data.get("sfx"),
        params=dict(data.get("params", {}) or {}),
        provider=str(data.get("provider", "dsp")).strip().lower(),
        prompt=data.get("prompt"),
        fallback_sfx=data.get("fallback_sfx"),
        strict_provider=bool(data.get("strict_provider", False)),
    )


def _parse_room(raw: str | dict[str, Any] | None) -> RoomConfig:
    if raw is None:
        return RoomConfig(preset="studio_dry", wet_mix=0.0)
    if isinstance(raw, str):
        preset = raw.strip().lower()
        return RoomConfig(preset=preset, wet_mix=0.0 if preset == "studio_dry" else 0.25)
    if not isinstance(raw, dict):
        raise ValidationError(f"room must be a preset string or mapping, got {raw!r}")
    preset = str(raw.get("preset", "studio_dry")).strip().lower()
    default_wet = 0.0 if preset == "studio_dry" else 0.25
    pd = raw.get("predelay_ms")
    return RoomConfig(
        preset=preset,
        wet_mix=float(raw.get("wet_mix", raw.get("mix", default_wet))),
        predelay_ms=float(pd) if pd is not None else None,
        decay_scale=float(raw.get("decay_scale", 1.0)),
        damping=float(raw.get("damping", 0.5)),
        stereo_width=float(raw.get("stereo_width", 1.0)),
        seed=int(raw.get("seed", 404)),
    )


def _parse_mastering(raw: dict[str, Any] | None) -> MasteringConfig:
    m = raw or {}
    if not isinstance(m, dict):
        raise ValidationError(f"mastering must be a mapping, got {raw!r}")
    tl = m.get("target_lufs")
    tp = m.get("true_peak_dbtp")
    return MasteringConfig(
        preset=str(m.get("preset", "cinema_stream")).strip().lower(),
        target_lufs=float(tl) if tl is not None else None,
        true_peak_dbtp=float(tp) if tp is not None else None,
        loudnorm_mode=str(m.get("loudnorm_mode", "two_pass")).strip().lower(),
        soft_knee_compressor=dict(m.get("soft_knee_compressor", {}) or {}),
        duck_dialogue_db=float(m.get("duck_dialogue_db", -5.5)),
        duck_cinema_fx_db=float(m.get("duck_cinema_fx_db", -3.5)),
        auto_level_transients=bool(m.get("auto_level_transients", False)),
        dynamic_jump_warn_db=float(m.get("dynamic_jump_warn_db", 22.0)),
        output_format=str(m.get("output_format", "wav16")).strip().lower(),
        bitrate=str(m.get("bitrate", "192k")),
        skip_loudnorm=bool(m.get("skip_loudnorm", False)),
    )


def _parse_soundscape_span(raw: dict[str, Any], default_end: float | None = None) -> SoundscapeSpanSpec:
    if not isinstance(raw, dict):
        raise ValidationError(f"Soundscape span must be a mapping, got {raw!r}")
    kind = str(raw.get("kind", raw.get("preset", ""))).strip().lower()
    if not kind:
        raise ValidationError("Soundscape span requires 'kind' (or 'preset')")
    end_raw = raw.get("end", default_end)
    return SoundscapeSpanSpec(
        kind=kind,
        start=float(raw.get("start", 0.0)),
        end=float(end_raw) if end_raw is not None else None,
        gain_db=float(raw.get("gain_db", -14.0)),
        density=float(raw.get("density", 1.0)),
        brightness=float(raw.get("brightness", 0.5)),
        stereo_width=float(raw.get("stereo_width", 1.0)),
        crossfade_s=float(raw.get("crossfade_s", 0.5)),
        seed=int(raw.get("seed", 2026)),
        params=dict(raw.get("params", {}) or {}),
    )


def _parse_event(raw: dict[str, Any], default_bus: str, base_dir: Path | None) -> SFXEventSpec:
    if not isinstance(raw, dict):
        raise ValidationError(f"Audio event must be a mapping, got {raw!r}")
    sample_raw = raw.get("sample") or raw.get("path")
    sample_path = resolve_path(sample_raw, base_dir)
    layers_raw = raw.get("layers") or []
    layers = [parse_recipe_layer(lr, base_dir=base_dir) for lr in layers_raw]

    recipe_obj: CustomRecipeSpec | None = None
    if isinstance(raw.get("recipe"), dict):
        recipe_obj = parse_sfx_recipe(raw["recipe"], base_dir=base_dir)
    elif isinstance(raw.get("recipe"), str):
        rpath = resolve_path(raw["recipe"], base_dir)
        assert rpath is not None
        recipe_obj = parse_sfx_recipe(load_manifest(rpath), base_dir=Path(rpath).parent)

    provider = str(raw.get("provider", "sample" if (sample_path and not raw.get("sfx") and not layers and not recipe_obj) else "dsp")).strip().lower()
    rs_raw = raw.get("room_send")
    dur_raw = raw.get("duration")
    var_raw = raw.get("variation")
    seed_raw = raw.get("seed")

    return SFXEventSpec(
        at=float(raw.get("at", raw.get("start_s", 0.0))),
        bus=str(raw.get("bus", default_bus)).strip().lower(),
        sfx=str(raw["sfx"]).strip().lower() if raw.get("sfx") else None,
        sample=sample_path,
        recipe=recipe_obj,
        layers=layers,
        provider=provider,
        prompt=raw.get("prompt"),
        fallback_sfx=str(raw["fallback_sfx"]).strip().lower() if raw.get("fallback_sfx") else None,
        strict_provider=bool(raw.get("strict_provider", False)),
        duration=float(dur_raw) if dur_raw is not None else None,
        params=dict(raw.get("params", {}) or {}),
        gain_db=float(raw.get("gain_db", 0.0)),
        pan=float(raw.get("pan", 0.0)),
        distance_m=float(raw.get("distance_m", 1.5)),
        doppler_mps=float(raw.get("doppler_mps", 0.0)),
        room_send=float(rs_raw) if rs_raw is not None else None,
        pitch_semitones=float(raw.get("pitch_semitones", 0.0)),
        pitch_jitter_st=float(raw.get("pitch_jitter_st", 0.0)),
        timbre_jitter=float(raw.get("timbre_jitter", 0.0)),
        gain_jitter_db=float(raw.get("gain_jitter_db", 0.0)),
        variation=int(var_raw) if var_raw is not None else None,
        seed=int(seed_raw) if seed_raw is not None else None,
        fade_in_ms=float(raw.get("fade_in_ms", 2.0)),
        fade_out_ms=float(raw.get("fade_out_ms", 6.0)),
        keyframes=dict(raw.get("keyframes", {}) or {}),
        label=raw.get("label"),
    )


def parse_scene_audio(data: dict[str, Any], base_dir: Path | None = None) -> SceneAudioConfig:
    """Hydrate a SceneAudioConfig from a raw YAML/JSON dictionary."""
    if "duration" not in data:
        raise ValidationError("Scene audio manifest requires 'duration' (seconds)")
    duration = float(data["duration"])

    spans: list[SoundscapeSpanSpec] = []
    sc_raw = data.get("soundscape")
    if isinstance(sc_raw, str) and sc_raw.strip():
        spans.append(SoundscapeSpanSpec(kind=sc_raw.strip().lower(), start=0.0, end=duration))
    elif isinstance(sc_raw, dict):
        spans.append(_parse_soundscape_span(sc_raw, default_end=duration))
    for sp in data.get("soundscape_spans") or []:
        spans.append(_parse_soundscape_span(sp, default_end=duration))

    room_raw = data.get("room", data.get("room_preset"))
    room = _parse_room(room_raw)

    dialogue: list[DialogueTrackSpec] = []
    for d in data.get("dialogue") or []:
        if not isinstance(d, dict):
            raise ValidationError(f"Dialogue entry must be a mapping, got {d!r}")
        p = resolve_path(d.get("path") or d.get("sample"), base_dir)
        if not p:
            raise ValidationError("Dialogue entry requires 'path'")
        rs = d.get("room_send")
        dialogue.append(
            DialogueTrackSpec(
                path=p,
                at=float(d.get("at", d.get("start_s", 0.0))),
                gain_db=float(d.get("gain_db", 0.0)),
                pan=float(d.get("pan", 0.0)),
                distance_m=float(d.get("distance_m", 1.2)),
                voice_fx=d.get("voice_fx", "voice_clean"),
                room_send=float(rs) if rs is not None else None,
                fade_in_ms=float(d.get("fade_in_ms", 4.0)),
                fade_out_ms=float(d.get("fade_out_ms", 8.0)),
                speaker=d.get("speaker"),
            )
        )

    foley = [_parse_event(e, "foley", base_dir) for e in (data.get("foley") or [])]
    sfx = [_parse_event(e, "sfx", base_dir) for e in (data.get("sfx") or [])]
    cinema_fx = [_parse_event(e, "cinema_fx", base_dir) for e in (data.get("cinema_fx") or [])]

    bus_gains = {
        "dialogue": 0.0,
        "foley": -1.5,
        "sfx": -1.0,
        "cinema_fx": -2.0,
        "ambience": 0.0,
    }
    for k, v in (data.get("bus_gains_db") or {}).items():
        bus_gains[str(k).lower()] = float(v)

    bus_sends = {
        "dialogue": 0.14,
        "foley": 0.30,
        "sfx": 0.25,
        "cinema_fx": 0.20,
        "ambience": 0.0,
    }
    for k, v in (data.get("bus_reverb_sends") or {}).items():
        bus_sends[str(k).lower()] = float(v)

    cfg = SceneAudioConfig(
        duration=duration,
        sample_rate=int(data.get("sample_rate", 48000)),
        channels=int(data.get("channels", 2)),
        soundscape=sc_raw,
        soundscape_spans=spans,
        room=room,
        dialogue=dialogue,
        foley=foley,
        sfx=sfx,
        cinema_fx=cinema_fx,
        bus_gains_db=bus_gains,
        bus_reverb_sends=bus_sends,
        mastering=_parse_mastering(data.get("mastering")),
        export_stems_dir=resolve_path(data.get("export_stems_dir"), base_dir),
        allow_dry_scene=bool(data.get("allow_dry_scene", False)),
        metadata=dict(data.get("metadata", {}) or {}),
    )
    cfg.validate()
    return cfg


def parse_sequence_audio(data: dict[str, Any], base_dir: Path | None = None) -> SequenceAudioConfig:
    """Hydrate a SequenceAudioConfig from a raw YAML/JSON dictionary."""
    scenes_raw = data.get("scenes") or []
    if not isinstance(scenes_raw, list) or not scenes_raw:
        raise ValidationError("Sequence audio manifest requires a non-empty 'scenes' list")
    scenes: list[dict[str, Any]] = []
    for entry in scenes_raw:
        e = dict(entry)
        if "manifest" in e:
            e["manifest"] = resolve_path(e["manifest"], base_dir)
        if "audio" in e:
            e["audio"] = resolve_path(e["audio"], base_dir)
        scenes.append(e)

    spans = [_parse_soundscape_span(sp) for sp in (data.get("soundscape_spans") or [])]
    room_raw = data.get("room", data.get("room_preset"))
    room = _parse_room(room_raw) if room_raw is not None else None

    return SequenceAudioConfig(
        scenes=scenes,
        soundscape_spans=spans,
        room=room,
        mastering=_parse_mastering(data.get("mastering")),
        sample_rate=int(data.get("sample_rate", 48000)),
        channels=int(data.get("channels", 2)),
        export_stems_dir=resolve_path(data.get("export_stems_dir"), base_dir),
    )
