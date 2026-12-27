"""5-Bus cinematic mixing console (Dialogue, Foley, SFX, CinemaFX, Ambience) with reverb sends, sidechain ducking & stems."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.audio_io import assert_finite_audio, db_to_linear, ensure_channels, load_audio
from ..core.envelopes import apply_fades
from ..core.types import SceneAudioConfig, SFXEventSpec
from ..providers.base import ProviderRegistry, resolve_event_audio
from ..soundscape.generator import generate_soundscape_spans
from ..spatial.acoustics import apply_room_reverb
from ..spatial.panner import spatialize_stereo
from ..voice.processor import process_voice
from .dynamics import apply_sidechain_ducking, apply_soft_knee_compressor

BUS_NAMES: tuple[str, ...] = ("dialogue", "foley", "sfx", "cinema_fx", "ambience")


@dataclass
class MixResult:
    """Output buffers from the 5-bus cinematic mixing console."""

    master: np.ndarray
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    event_count: int = 0
    has_audio: bool = False


def _place_clip(bus: np.ndarray, clip_st: np.ndarray, start_s: float, sr: int) -> bool:
    n = bus.shape[0]
    start_idx = int(round(float(start_s) * sr))
    if start_idx < 0:
        skip = -start_idx
        if skip >= clip_st.shape[0]:
            return False
        clip_st = clip_st[skip:]
        start_idx = 0
    if start_idx >= n or clip_st.shape[0] == 0:
        return False
    end_idx = min(n, start_idx + clip_st.shape[0])
    bus[start_idx:end_idx] += clip_st[: end_idx - start_idx]
    return True


def mix_scene_buses(
    cfg: SceneAudioConfig,
    registry: ProviderRegistry | None = None,
) -> MixResult:
    """
    Render and mix all 5 audio buses (dialogue, foley, sfx, cinema_fx, ambience) with:
      - Physical SFX & custom YAML recipe synthesis via provider registry
      - Voice FX chains & dialogue-driven sidechain ducking on ambience and cinema_fx
      - Per-event 3D spatial panning, ITD micro-delay, distance attenuation & Doppler
      - Shared physical Convolution Reverb send matching the scene's acoustic space
      - Optional soft-knee bus glue compression and clean stereo/mono output
    """
    sr = int(cfg.sample_rate)
    n = max(64, int(round(float(cfg.duration) * sr)))
    buses: dict[str, np.ndarray] = {name: np.zeros((n, 2), dtype=np.float32) for name in BUS_NAMES}
    reverb_send_bus = np.zeros((n, 2), dtype=np.float32)
    has_any = False
    event_count = 0

    room_active = cfg.room.preset.strip().lower() != "studio_dry" and cfg.room.wet_mix > 1e-4

    # 1. Dialogue bus with voice FX chains
    for idx, d in enumerate(cfg.dialogue):
        raw, _ = load_audio(d.path, target_sr=sr, channels=2)
        proc = process_voice(raw, sr=sr, preset=d.voice_fx, seed=2026 + idx * 97)
        proc = apply_fades(proc, sr=sr, fade_in_ms=d.fade_in_ms, fade_out_ms=d.fade_out_ms)
        proc = spatialize_stereo(proc, sr=sr, pan=d.pan, distance_m=d.distance_m)
        proc = proc * db_to_linear(d.gain_db)
        if _place_clip(buses["dialogue"], proc, d.at, sr):
            has_any = True
            event_count += 1
            if room_active:
                send_lvl = float(d.room_send if d.room_send is not None else cfg.bus_reverb_sends.get("dialogue", 0.14))
                if send_lvl > 1e-4:
                    _place_clip(reverb_send_bus, proc * send_lvl, d.at, sr)

    # 2. Foley, SFX & CinemaFX buses
    all_events: list[tuple[str, SFXEventSpec]] = (
        [("foley", e) for e in cfg.foley]
        + [("sfx", e) for e in cfg.sfx]
        + [("cinema_fx", e) for e in cfg.cinema_fx]
    )
    for idx, (default_bus, ev) in enumerate(all_events):
        bus_name = ev.bus if ev.bus in buses else default_bus
        clip = resolve_event_audio(ev, sr=sr, event_index=idx, registry=registry)
        clip = apply_fades(clip, sr=sr, fade_in_ms=ev.fade_in_ms, fade_out_ms=ev.fade_out_ms)
        clip = spatialize_stereo(
            clip,
            sr=sr,
            pan=ev.pan,
            distance_m=ev.distance_m,
            doppler_mps=ev.doppler_mps,
            keyframes=ev.keyframes,
        )
        clip = clip * db_to_linear(ev.gain_db)
        if _place_clip(buses[bus_name], clip, ev.at, sr):
            has_any = True
            event_count += 1
            if room_active:
                send_lvl = float(ev.room_send if ev.room_send is not None else cfg.bus_reverb_sends.get(bus_name, 0.25))
                # Deeper distance naturally feeds more acoustic space
                dist_boost = min(1.5, max(0.8, float(ev.distance_m) / 2.2))
                if send_lvl > 1e-4:
                    _place_clip(reverb_send_bus, clip * (send_lvl * dist_boost), ev.at, sr)

    # 3. Multi-layer soundscape / ambience bus
    if cfg.soundscape_spans:
        buses["ambience"] = generate_soundscape_spans(cfg.duration, cfg.soundscape_spans, sr=sr)
        if float(np.max(np.abs(buses["ambience"]))) > 1e-6:
            has_any = True

    # Apply per-bus faders
    for bname in BUS_NAMES:
        g_db = float(cfg.bus_gains_db.get(bname, 0.0))
        if abs(g_db) > 1e-3:
            buses[bname] = buses[bname] * db_to_linear(g_db)

    # 4. Automatic dialogue sidechain ducking on ambience and cinema_fx
    if float(np.max(np.abs(buses["dialogue"]))) > 1e-4:
        buses["ambience"] = apply_sidechain_ducking(
            buses["ambience"],
            buses["dialogue"],
            sr=sr,
            duck_db=cfg.mastering.duck_dialogue_db,
        )
        buses["cinema_fx"] = apply_sidechain_ducking(
            buses["cinema_fx"],
            buses["dialogue"],
            sr=sr,
            duck_db=cfg.mastering.duck_cinema_fx_db,
        )

    # 5. Shared convolution room return
    reverb_return = np.zeros((n, 2), dtype=np.float32)
    if room_active and float(np.max(np.abs(reverb_send_bus))) > 1e-5:
        wet_only = apply_room_reverb(reverb_send_bus, cfg.room, sr=sr, wet_mix=1.0, keep_length=True)
        # Subtract dry pass so return contains pure wet room reflections scaled by room.wet_mix
        reverb_return = wet_only * float(np.clip(cfg.room.wet_mix, 0.0, 1.0))

    mix = (
        buses["dialogue"]
        + buses["foley"]
        + buses["sfx"]
        + buses["cinema_fx"]
        + buses["ambience"]
        + reverb_return
    )
    assert_finite_audio(mix, context="summed 5-bus mix")

    # 6. Optional soft-knee bus glue compressor
    skc = cfg.mastering.soft_knee_compressor or {}
    if skc.get("enabled", False):
        mix = apply_soft_knee_compressor(
            mix,
            sr=sr,
            threshold_db=float(skc.get("threshold_db", -12.0)),
            ratio=float(skc.get("ratio", 2.2)),
            knee_db=float(skc.get("knee_db", 6.0)),
            attack_ms=float(skc.get("attack_ms", 10.0)),
            release_ms=float(skc.get("release_ms", 110.0)),
            makeup_db=float(skc.get("makeup_db", 0.0)),
        )

    # Soft safety headroom trim prior to mastering limiter
    peak = float(np.max(np.abs(mix))) if mix.size > 0 else 0.0
    if peak > 0.96:
        mix = mix * (0.96 / peak)

    out_master = ensure_channels(mix, cfg.channels)
    out_stems = {name: ensure_channels(buf, cfg.channels) for name, buf in buses.items()}
    out_stems["reverb_return"] = ensure_channels(reverb_return, cfg.channels)

    assert_finite_audio(out_master, context="final master mix")
    return MixResult(master=out_master, stems=out_stems, event_count=event_count, has_audio=has_any)
