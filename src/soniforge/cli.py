"""Headless AI-native CLI for SoniForge v1.0."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .bridge.cineforge_sync import spot_from_cineforge
from .core.config import (
    dump_manifest,
    load_manifest,
    parse_scene_audio,
    parse_sequence_audio,
    parse_sfx_recipe,
)
from .core.envelopes import EASING_PRESETS
from .core.types import CustomRecipeSpec, SoniForgeError
from .core.validator import export_json_schema, validate_manifest
from .mix.mastering import MASTERING_PRESETS
from .pipeline import render_scene, render_sequence, render_sfx
from .providers.base import default_registry
from .qa.visualizer import inspect_audio
from .soundscape.generator import SOUNDSCAPE_PRESETS
from .spatial.acoustics import ROOM_PRESETS
from .synth.composer import VALID_LAYER_GENERATORS, VALID_LAYER_ROLES
from .synth.registry import SFX_CATEGORIES, SFX_PRESETS
from .voice.processor import VOICE_FX_PRESETS


def _cmd_sfx(args: argparse.Namespace) -> int:
    target = args.preset_or_manifest
    p = Path(target)
    if p.exists() and p.is_file():
        data = load_manifest(p)
        if args.validate:
            vrep = validate_manifest(data, kind="sfx", base_dir=p.parent)
            if vrep.status != "pass":
                print(json.dumps(asdict(vrep), indent=2, ensure_ascii=False), file=sys.stderr)
                return 2
        spec = parse_sfx_recipe(data, base_dir=p.parent)
    else:
        spec = CustomRecipeSpec(
            name=target,
            sfx=target.strip().lower(),
            duration=args.duration,
            sample_rate=args.sample_rate,
            channels=args.channels,
            room_preset=args.room,
            room_mix=args.room_mix if args.room else 0.0,
            seed=args.seed,
            variation=args.variation,
            variations=args.variations,
            params={"intensity": args.intensity, "brightness": args.brightness},
        )
    if args.duration is not None:
        spec.duration = args.duration
    if args.variations and args.variations > 1:
        spec.variations = args.variations
    if args.room:
        spec.room_preset = args.room
        spec.room_mix = args.room_mix

    qa_dir = args.qa_dir
    if args.qa and not qa_dir:
        qa_dir = str(Path(args.out).with_suffix("")) + "_qa"

    res = render_sfx(spec, out_path=args.out, qa_dir=qa_dir)
    payload = {
        "status": "ok",
        "outputs": res["outputs"],
        "variations": res["variations"],
        "sample_rate": res["sample_rate"],
        "channels": res["channels"],
        "qa_status": res["qa_report"].status if res["qa_report"] else None,
        "qa_sheet": res["qa_report"].qa_sheet_path if res["qa_report"] else None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    kind = "sequence" if "scenes" in data else "scene"
    if args.validate:
        vrep = validate_manifest(data, kind=kind, base_dir=mpath.parent)
        if vrep.status == "fail" or (args.strict and vrep.status != "pass"):
            print(json.dumps(asdict(vrep), indent=2, ensure_ascii=False), file=sys.stderr)
            return 2

    qa_dir = args.qa_dir
    if args.qa and not qa_dir:
        qa_dir = str(Path(args.out).with_suffix("")) + "_qa"

    if kind == "sequence":
        seq_cfg = parse_sequence_audio(data, base_dir=mpath.parent)
        res = render_sequence(seq_cfg, out_path=args.out, qa_dir=qa_dir)
    else:
        cfg = parse_scene_audio(data, base_dir=mpath.parent)
        res = render_scene(cfg, out_path=args.out, stems_dir=args.stems_dir, qa_dir=qa_dir)

    payload = {
        "status": "ok",
        "output_path": res.output_path,
        "duration_s": res.duration_s,
        "sample_rate": res.sample_rate,
        "channels": res.channels,
        "event_count": res.event_count,
        "stem_paths": res.stem_paths,
        "qa_status": res.qa_report.status if res.qa_report else None,
        "qa_sheet": res.qa_report.qa_sheet_path if res.qa_report else None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_sync_cineforge(args: argparse.Namespace) -> int:
    manifest = spot_from_cineforge(
        args.cineforge_input,
        out_manifest=args.out,
        surface=args.surface,
        room_preset=args.room,
        soundscape=args.soundscape,
    )
    payload = {
        "status": "ok",
        "out_manifest": str(args.out),
        "duration_s": manifest["duration"],
        "foley_events_spotted": len(manifest.get("foley") or []),
        "sfx_events_spotted": len(manifest.get("sfx") or []),
        "dialogue_tracks": len(manifest.get("dialogue") or []),
        "soundscape": manifest.get("soundscape"),
        "room": manifest.get("room"),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    rep = validate_manifest(args.manifest, kind=args.kind, check_assets=not args.no_assets)
    print(json.dumps(asdict(rep), indent=2, ensure_ascii=False))
    if args.strict:
        return 0 if rep.status == "pass" else 2
    return 0 if rep.status != "fail" else 2


def _cmd_qa(args: argparse.Namespace) -> int:
    report = inspect_audio(
        args.audio,
        out_dir=args.out_dir,
        target_lufs=args.target_lufs,
        jump_warn_db=args.jump_warn_db,
    )
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0 if report.status != "fail" else 2


def _cmd_presets(args: argparse.Namespace) -> int:
    cat = args.category.strip().lower()
    full = {
        "sfx_count": len(SFX_PRESETS),
        "sfx_categories": SFX_CATEGORIES,
        "soundscapes": sorted(SOUNDSCAPE_PRESETS),
        "rooms": sorted(ROOM_PRESETS),
        "voice_fx": list(VOICE_FX_PRESETS),
        "mastering_presets": MASTERING_PRESETS,
        "recipe_layer_roles": sorted(VALID_LAYER_ROLES),
        "recipe_layer_generators": sorted(VALID_LAYER_GENERATORS),
        "easing_presets": list(EASING_PRESETS),
        "providers": default_registry().list_providers(),
    }
    if cat == "all":
        print(json.dumps(full, indent=2))
    elif cat == "sfx":
        print(json.dumps({"sfx_count": len(SFX_PRESETS), "sfx_categories": SFX_CATEGORIES}, indent=2))
    elif cat in full:
        print(json.dumps({cat: full[cat]}, indent=2))
    elif cat in SFX_CATEGORIES:
        print(json.dumps({cat: SFX_CATEGORIES[cat]}, indent=2))
    else:
        raise SoniForgeError(f"Unknown presets category '{args.category}'")
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    print(json.dumps(export_json_schema(args.kind), indent=2))
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    proj = Path(args.directory)
    proj.mkdir(parents=True, exist_ok=True)
    recipe_sample = {
        "name": "heavy_vault_bolt",
        "sample_rate": 48000,
        "channels": 2,
        "room_preset": "metal_corridor",
        "room_mix": 0.25,
        "variations": 3,
        "pitch_jitter_st": 0.4,
        "layers": [
            {
                "role": "transient",
                "generator": "noise_band",
                "delay_ms": 0.0,
                "duration_s": 0.05,
                "gain_db": -2.0,
                "params": {"color": "white", "low_hz": 1800, "high_hz": 8500},
                "envelope": {"attack_ms": 0.4, "tau_ms": 11.0},
            },
            {
                "role": "body",
                "generator": "modal",
                "delay_ms": 4.0,
                "duration_s": 0.42,
                "gain_db": 0.0,
                "params": {"base_hz": 260, "material": "steel", "decay_s": 0.19, "brightness": 0.8},
            },
            {
                "role": "sub",
                "generator": "pitch_drop",
                "delay_ms": 0.0,
                "duration_s": 0.28,
                "gain_db": -1.5,
                "params": {"start_hz": 160, "end_hz": 42, "sweep_ms": 28, "decay_ms": 110},
            },
        ],
    }
    scene_sample = {
        "duration": 4.0,
        "sample_rate": 48000,
        "channels": 2,
        "soundscape": {"kind": "night_city", "gain_db": -15.0},
        "room": {"preset": "alley_slapback", "wet_mix": 0.26},
        "foley": [
            {"at": 0.25, "sfx": "footstep_concrete", "params": {"gait": "run"}, "pan": -0.45, "variation": 0, "pitch_jitter_st": 0.45},
            {"at": 0.62, "sfx": "footstep_concrete", "params": {"gait": "run"}, "pan": -0.20, "variation": 1, "pitch_jitter_st": 0.45},
            {"at": 0.98, "sfx": "footstep_concrete", "params": {"gait": "run"}, "pan": 0.05, "variation": 2, "pitch_jitter_st": 0.45},
            {"at": 1.35, "sfx": "footstep_concrete", "params": {"gait": "run"}, "pan": 0.30, "variation": 3, "pitch_jitter_st": 0.45},
        ],
        "sfx": [
            {"at": 1.80, "sfx": "door_metal_clang", "gain_db": -1.5, "pan": 0.35, "distance_m": 2.4},
        ],
        "cinema_fx": [
            {"at": 0.0, "sfx": "tension_riser", "duration": 1.8, "gain_db": -8.0},
            {"at": 1.80, "sfx": "sub_boom", "gain_db": -3.0},
        ],
        "mastering": {"preset": "cinema_stream", "loudnorm_mode": "two_pass"},
    }
    p1 = dump_manifest(proj / "sfx_recipe.yaml", recipe_sample)
    p2 = dump_manifest(proj / "scene_audio.yaml", scene_sample)
    print(json.dumps({"status": "ok", "created": [str(p1), str(p2)]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soniforge",
        description="SoniForge v1.0 — Headless AI-native Cinematic SFX, Foley, Soundscape & Mastering Engine",
    )
    parser.add_argument("--version", action="version", version=f"soniforge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sfx = sub.add_parser("sfx", help="Synthesize a physical SFX preset or custom multi-layer YAML recipe to WAV/FLAC/MP3")
    p_sfx.add_argument("preset_or_manifest", help="Built-in preset name (e.g. door_wood_slam) OR path to custom recipe YAML")
    p_sfx.add_argument("--out", "-o", required=True, help="Output audio path (e.g. out/slam.wav)")
    p_sfx.add_argument("--duration", type=float, default=None, help="Optional override duration in seconds")
    p_sfx.add_argument("--intensity", type=float, default=0.9, help="Physical impact intensity (default: 0.9)")
    p_sfx.add_argument("--brightness", type=float, default=0.55, help="Spectral brightness 0..1 (default: 0.55)")
    p_sfx.add_argument("--sample-rate", type=int, default=48000, help="Sample rate Hz (default: 48000)")
    p_sfx.add_argument("--channels", type=int, choices=[1, 2], default=2, help="Channels 1 or 2 (default: 2)")
    p_sfx.add_argument("--room", default=None, help="Optional acoustic room_preset (e.g. alley_slapback)")
    p_sfx.add_argument("--room-mix", type=float, default=0.25, help="Reverb wet mix 0..1 (default: 0.25)")
    p_sfx.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    p_sfx.add_argument("--variation", type=int, default=0, help="Starting round-robin variation index")
    p_sfx.add_argument("--variations", type=int, default=1, help="Export N distinct round-robin variants (_v01.._vNN)")
    p_sfx.add_argument("--validate", action="store_true", help="Run strict validation when rendering a YAML recipe")
    p_sfx.add_argument("--qa", action="store_true", help="Generate visual Audio QA sheet and qa_report.json")
    p_sfx.add_argument("--qa-dir", default=None, help="Output directory for Audio QA artifacts")
    p_sfx.set_defaults(func=_cmd_sfx)

    p_ren = sub.add_parser("render", help="Render a full 5-bus scene or multi-scene sequence audio manifest with mastering")
    p_ren.add_argument("manifest", help="Path to scene or sequence audio YAML/JSON manifest")
    p_ren.add_argument("--out", "-o", required=True, help="Output audio file (.wav/.flac/.mp3/.aac)")
    p_ren.add_argument("--stems-dir", default=None, help="Optional directory to export isolated 24-bit WAV stems")
    p_ren.add_argument("--validate", action="store_true", help="Run preflight manifest validation before rendering")
    p_ren.add_argument("--strict", action="store_true", help="When combined with --validate, fail on warnings too")
    p_ren.add_argument("--qa", action="store_true", help="Run visual & quantitative Audio QA after mastering")
    p_ren.add_argument("--qa-dir", default=None, help="Output directory for audio_qa_sheet.png & qa_report.json")
    p_ren.set_defaults(func=_cmd_render)

    p_sync = sub.add_parser("sync-cineforge", help="Auto-spot footsteps, HingedPlane doors, stereo pan & dialogue from CineForge shot.yaml or pose_map.json")
    p_sync.add_argument("cineforge_input", help="Path to CineForge shot.yaml or pose_map.json")
    p_sync.add_argument("--out", "-o", required=True, help="Output SoniForge scene YAML manifest path")
    p_sync.add_argument("--surface", default="concrete", choices=["concrete", "gravel", "wood", "metal", "sand", "water", "snow"], help="Ground surface material for footsteps")
    p_sync.add_argument("--room", default=None, help="Override acoustic room_preset")
    p_sync.add_argument("--soundscape", default=None, help="Override soundscape preset")
    p_sync.set_defaults(func=_cmd_sync_cineforge)

    p_val = sub.add_parser("validate", help="Strict zero-slacking preflight validator (anti-beep, anti-machine-gun, acoustic & schema gates)")
    p_val.add_argument("manifest", help="Path to SoniForge sfx, scene, or sequence manifest")
    p_val.add_argument("--kind", choices=["auto", "sfx", "scene", "sequence"], default="auto", help="Manifest kind")
    p_val.add_argument("--no-assets", action="store_true", help="Skip checking external audio files on disk")
    p_val.add_argument("--strict", action="store_true", help="Fail (exit code 2) on ANY warning as well as error")
    p_val.set_defaults(func=_cmd_validate)

    p_qa = sub.add_parser("qa", help="Inspect any audio/video file -> render 4-panel dark-studio audio_qa_sheet.png + qa_report.json")
    p_qa.add_argument("audio", help="Path to WAV/FLAC/MP3/AAC/MP4 file")
    p_qa.add_argument("--out-dir", "-o", required=True, help="Output directory for audio_qa_sheet.png & qa_report.json")
    p_qa.add_argument("--target-lufs", type=float, default=-16.0, help="Target integrated loudness in LUFS (default: -16.0)")
    p_qa.add_argument("--jump-warn-db", type=float, default=22.0, help="Dynamic jump warning threshold dB (default: 22.0)")
    p_qa.set_defaults(func=_cmd_qa)

    p_pre = sub.add_parser("presets", help="List all 64 SFX presets, 12 soundscapes, 10 rooms, 8 voice FX, mastering presets & providers")
    p_pre.add_argument("--category", default="all", help="Filter category (all|sfx|soundscapes|rooms|voice_fx|mastering_presets|providers)")
    p_pre.set_defaults(func=_cmd_presets)

    p_sch = sub.add_parser("schema", help="Export machine-readable JSON Schema for sfx, scene, or sequence manifests")
    p_sch.add_argument("kind", choices=["sfx", "scene", "sequence"], help="Manifest schema kind")
    p_sch.set_defaults(func=_cmd_schema)

    p_init = sub.add_parser("init", help="Scaffold starter SoniForge custom recipe and scene manifests")
    p_init.add_argument("directory", help="Target directory")
    p_init.set_defaults(func=_cmd_init)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SoniForgeError as exc:
        print(json.dumps({"status": "error", "error": type(exc).__name__, "message": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
