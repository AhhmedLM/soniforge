"""Automatic audio spotting from CineForge pose_map.json, shot.yaml, and sequence.yaml manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import dump_manifest, load_manifest, resolve_path
from ..core.types import ValidationError

SURFACE_TO_FOOTSTEP: dict[str, str] = {
    "concrete": "footstep_concrete",
    "gravel": "footstep_gravel",
    "wood": "footstep_wood",
    "metal": "footstep_metal",
    "sand": "footstep_sand",
    "water": "footstep_water",
    "snow": "footstep_snow",
}

AMBIENCE_TO_SOUNDSCAPE: dict[str, str] = {
    "desert_wind": "desert_wind",
    "hearth_interior": "hearth_interior",
    "high_wind": "high_wind",
    "rain_soft": "rain_storm",
    "night_air": "night_city",
}

DEFAULT_ROOM_BY_SOUNDSCAPE: dict[str, str] = {
    "desert_wind": "open_desert",
    "high_wind": "canyon_echo",
    "hearth_interior": "wooden_hall",
    "rain_storm": "alley_slapback",
    "night_city": "alley_slapback",
    "cyberpunk_alley": "alley_slapback",
    "dungeon_cavern": "stone_cathedral",
    "spaceship_bridge": "metal_corridor",
    "room_tone_quiet": "small_room",
    "forest_day": "open_desert",
    "ocean_shore": "open_desert",
    "battlefield_distant": "canyon_echo",
}


def _screen_x_to_pan(x_px: float, width: float) -> float:
    norm = (float(x_px) / max(1.0, float(width))) * 2.0 - 1.0
    return round(max(-0.85, min(0.85, norm * 0.85)), 3)


def _gait_from_speed_px(speed_px_s: float) -> tuple[str, float, float]:
    """Map horizontal screen velocity (px/s) to (gait_name, intensity, gain_db)."""
    if speed_px_s < 55.0:
        return "sneak", 0.55, -7.5
    if speed_px_s < 180.0:
        return "walk", 0.78, -5.0
    if speed_px_s < 360.0:
        return "jog", 0.95, -3.5
    if speed_px_s < 560.0:
        return "run", 1.12, -2.5
    return "sprint", 1.30, -1.5


def spot_from_pose_map(
    pose_map_data: dict[str, Any],
    surface: str = "concrete",
    char_z_depth: float = 1.0,
) -> tuple[float, list[dict[str, Any]]]:
    """
    Extract frame-accurate L/R footstep impact & landing events from a CineForge pose_map.json.
    Automatically computes:
      - Exact rising edge of `feet_contact.left` / `feet_contact.right`
      - Heavy landing detection when transitioning from airborne (both false) -> grounded
      - Instantaneous velocity-driven gait & intensity
      - Screen-X stereo panning
      - Round-robin variation indices + micro-jitter (zero machine-gun repetition!)
    """
    surf = surface.strip().lower()
    if surf not in SURFACE_TO_FOOTSTEP:
        raise ValidationError(
            f"Unknown footstep surface '{surface}'. Available: {sorted(SURFACE_TO_FOOTSTEP)}"
        )
    step_preset = SURFACE_TO_FOOTSTEP[surf]

    fps = max(1, int(pose_map_data.get("fps", 24)))
    total_frames = int(pose_map_data.get("total_frames", 0))
    res = pose_map_data.get("resolution") or [1920, 1080]
    width = float(res[0]) if isinstance(res, (list, tuple)) and len(res) >= 1 else 1920.0
    duration = float(total_frames) / float(fps) if total_frames > 0 else 0.0

    foley_events: list[dict[str, Any]] = []
    var_counter = 0

    chars = pose_map_data.get("characters") or {}
    for cname, cdata in chars.items():
        frames = cdata.get("frames") or []
        if not frames:
            continue
        duration = max(duration, float(frames[-1].get("time_s", 0.0)) + (1.0 / fps))
        prev_l = False
        prev_r = False
        airborne_frames = 0
        last_step_t = -1.0

        for idx, fr in enumerate(frames):
            t = float(fr.get("time_s", idx / float(fps)))
            fc = fr.get("feet_contact") or {}
            cur_l = bool(fc.get("left", False))
            cur_r = bool(fc.get("right", False))

            # Estimate instantaneous screen speed px/s
            rx = float(fr.get("root_x", width * 0.5))
            if idx > 0 and "root_x" in frames[idx - 1]:
                prev_t = float(frames[idx - 1].get("time_s", (idx - 1) / float(fps)))
                dt = max(1e-3, t - prev_t)
                speed_px = abs(rx - float(frames[idx - 1]["root_x"])) / dt
            else:
                speed_px = 140.0

            pan = _screen_x_to_pan(rx, width)
            dist_m = round(max(1.0, 1.4 + float(char_z_depth) * 1.8), 2)

            if not cur_l and not cur_r:
                airborne_frames += 1
            else:
                # Landing from a real jump (>= 4 airborne frames)
                if airborne_frames >= 4 and (t - last_step_t) >= 0.12:
                    foley_events.append(
                        {
                            "at": round(t, 4),
                            "sfx": "body_land_heavy",
                            "gain_db": -2.5,
                            "pan": pan,
                            "distance_m": dist_m,
                            "variation": var_counter,
                            "pitch_jitter_st": 0.4,
                            "gain_jitter_db": 0.6,
                            "label": f"{cname}_jump_land",
                        }
                    )
                    var_counter += 1
                    last_step_t = t
                else:
                    l_rise = cur_l and not prev_l
                    r_rise = cur_r and not prev_r
                    if (l_rise or r_rise) and (t - last_step_t) >= 0.11:
                        gait, intensity, g_db = _gait_from_speed_px(speed_px)
                        foot_side = "left" if l_rise else "right"
                        foley_events.append(
                            {
                                "at": round(t, 4),
                                "sfx": step_preset,
                                "params": {"gait": gait, "intensity": intensity},
                                "gain_db": g_db,
                                "pan": pan,
                                "distance_m": dist_m,
                                "variation": var_counter,
                                "pitch_jitter_st": 0.45,
                                "timbre_jitter": 0.08,
                                "gain_jitter_db": 0.8,
                                "label": f"{cname}_{foot_side}_step",
                            }
                        )
                        var_counter += 1
                        last_step_t = t
                        # Add subtle cloth whoosh on fast sprint/run strides every other step
                        if gait in ("run", "sprint") and var_counter % 2 == 0:
                            foley_events.append(
                                {
                                    "at": round(max(0.0, t - 0.03), 4),
                                    "sfx": "cloth_rustle",
                                    "gain_db": -12.0,
                                    "pan": pan,
                                    "distance_m": dist_m,
                                    "variation": var_counter,
                                    "pitch_jitter_st": 0.6,
                                    "label": f"{cname}_stride_cloth",
                                }
                            )
                airborne_frames = 0

            prev_l, prev_r = cur_l, cur_r

    foley_events.sort(key=lambda e: float(e["at"]))
    return round(max(0.5, duration), 4), foley_events


def _spot_hinged_props(props: list[dict[str, Any]], width: float) -> list[dict[str, Any]]:
    """Spot creak + slam/latch SFX from CineForge HingedPlane animated props."""
    events: list[dict[str, Any]] = []
    var_idx = 0
    for prop in props:
        hinged = prop.get("hinged")
        if not isinstance(hinged, dict):
            continue
        pname = str(prop.get("name", "door"))
        kf_map = hinged.get("keyframes") or prop.get("keyframes") or {}
        track = kf_map.get("progress") or kf_map.get("angle_deg")
        if not isinstance(track, list) or len(track) < 2:
            continue
        is_metal = any(tok in pname.lower() for tok in ("metal", "steel", "iron", "vault", "gate", "blast", "sci"))
        # Estimate X position from start_quad if present
        sq = hinged.get("start_quad")
        if isinstance(sq, list) and sq and isinstance(sq[0], (list, tuple)):
            mean_x = sum(float(pt[0]) for pt in sq) / len(sq)
            pan = _screen_x_to_pan(mean_x, width)
        else:
            pan = 0.0

        ordered = sorted(track, key=lambda k: float(k["t"]))
        for i in range(len(ordered) - 1):
            t0, v0 = float(ordered[i]["t"]), float(ordered[i]["v"])
            t1, v1 = float(ordered[i + 1]["t"]), float(ordered[i + 1]["v"])
            dt = t1 - t0
            dv = abs(v1 - v0)
            if dt <= 0.03 or dv < 1e-3:
                continue
            # Normalize velocity (progress 0..1 vs angle 0..90 deg)
            norm_dv = dv / 90.0 if "angle_deg" in kf_map else dv
            speed = norm_dv / dt
            if speed >= 1.8:
                # Fast swing -> door slam / metal clang at end of swing
                events.append(
                    {
                        "at": round(t1, 4),
                        "sfx": "door_metal_clang" if is_metal else "door_wood_slam",
                        "gain_db": -2.0,
                        "pan": pan,
                        "distance_m": 2.2,
                        "variation": var_idx,
                        "pitch_jitter_st": 0.35,
                        "label": f"{pname}_slam",
                    }
                )
            else:
                # Slow/medium swing -> creak or metal slide across segment + latch click at endpoint
                events.append(
                    {
                        "at": round(t0, 4),
                        "sfx": "door_metal_slide" if is_metal else "door_wood_creak",
                        "duration": round(min(2.5, max(0.35, dt)), 3),
                        "gain_db": -5.5,
                        "pan": pan,
                        "distance_m": 2.2,
                        "variation": var_idx,
                        "pitch_jitter_st": 0.4,
                        "label": f"{pname}_swing",
                    }
                )
                events.append(
                    {
                        "at": round(t1, 4),
                        "sfx": "door_latch_click",
                        "gain_db": -7.0,
                        "pan": pan,
                        "distance_m": 2.0,
                        "variation": var_idx + 1,
                        "label": f"{pname}_latch",
                    }
                )
            var_idx += 2
    return events


def spot_from_shot(
    shot_path: str | Path,
    surface: str = "concrete",
    room_preset: str | None = None,
    soundscape: str | None = None,
) -> dict[str, Any]:
    """Analyze a CineForge shot.yaml manifest and build a complete, strict-valid SoniForge scene manifest dict."""
    spath = Path(shot_path)
    base_dir = spath.parent
    data = load_manifest(spath)
    duration = float(data.get("duration", 3.0))
    width = float(data.get("width", 1920))

    foley: list[dict[str, Any]] = []
    sfx: list[dict[str, Any]] = []
    dialogue: list[dict[str, Any]] = []

    for ch in data.get("characters") or []:
        cname = str(ch.get("name", "character"))
        z_depth = float(ch.get("z_depth", 1.0))
        if ch.get("pose_map"):
            pm_path = resolve_path(str(ch["pose_map"]), base_dir)
            if pm_path and Path(pm_path).exists():
                pm_data = load_manifest(pm_path)
                _, char_steps = spot_from_pose_map(pm_data, surface=surface, char_z_depth=z_depth)
                foley.extend(char_steps)
        if ch.get("audio"):
            aud_path = resolve_path(str(ch["audio"]), base_dir)
            if aud_path:
                dialogue.append(
                    {
                        "path": aud_path,
                        "at": float(ch.get("lead_in", 0.22)),
                        "voice_fx": "voice_cinematic_warm",
                        "speaker": cname,
                    }
                )

    sfx.extend(_spot_hinged_props(data.get("props") or [], width=width))

    # Preserve any existing CineForge audio config hints
    au = data.get("audio") or {}
    amb_kind = soundscape or au.get("soundscape") or AMBIENCE_TO_SOUNDSCAPE.get(str(au.get("ambience_kind", "")).lower())
    if not amb_kind:
        amb_kind = "room_tone_quiet"
    if isinstance(amb_kind, dict):
        amb_name = str(amb_kind.get("kind", "room_tone_quiet"))
    else:
        amb_name = str(amb_kind)

    resolved_room = room_preset or au.get("room_preset") or DEFAULT_ROOM_BY_SOUNDSCAPE.get(amb_name, "small_room")

    # Carry forward any pre-authored CineForge foley_events/sfx_tracks
    for idx, ev in enumerate(au.get("foley_events") or []):
        ev_copy = dict(ev)
        if ev_copy.get("sample") or ev_copy.get("path"):
            ev_copy["sample"] = resolve_path(ev_copy.get("sample") or ev_copy.get("path"), base_dir)
            ev_copy.pop("path", None)
        ev_copy.setdefault("variation", idx)
        foley.append(ev_copy)
    for idx, ev in enumerate(au.get("sfx_tracks") or []):
        ev_copy = dict(ev)
        if ev_copy.get("path") or ev_copy.get("sample"):
            ev_copy["sample"] = resolve_path(ev_copy.get("sample") or ev_copy.get("path"), base_dir)
            ev_copy.pop("path", None)
        ev_copy.setdefault("variation", idx)
        sfx.append(ev_copy)

    # Filter out-of-bounds timestamps cleanly
    foley = [e for e in foley if 0.0 <= float(e.get("at", 0.0)) <= duration]
    sfx = [e for e in sfx if 0.0 <= float(e.get("at", 0.0)) <= duration]

    return {
        "duration": round(duration, 4),
        "sample_rate": 48000,
        "channels": 2,
        "soundscape": {"kind": amb_name, "gain_db": -16.0},
        "room": {"preset": resolved_room, "wet_mix": 0.24},
        "dialogue": dialogue,
        "foley": foley,
        "sfx": sfx,
        "cinema_fx": [],
        "mastering": {
            "preset": "cinema_stream",
            "target_lufs": float(au.get("target_lufs", -16.0)),
            "loudnorm_mode": str(au.get("loudnorm_mode", "two_pass")),
            "duck_dialogue_db": float(au.get("duck_ambience_db", -5.5)),
        },
        "metadata": {
            "spotted_from": str(spath),
            "surface": surface,
            "engine": "soniforge-cineforge-sync",
        },
    }


def spot_from_cineforge(
    input_path: str | Path,
    out_manifest: str | Path | None = None,
    surface: str = "concrete",
    room_preset: str | None = None,
    soundscape: str | None = None,
) -> dict[str, Any]:
    """
    Auto-detect CineForge manifest type (`pose_map.json` vs `shot.yaml`) and generate a
    complete, strict-valid SoniForge scene manifest (optionally writing it to disk).
    """
    p = Path(input_path)
    data = load_manifest(p)

    if "schema_version" in data and "characters" in data and isinstance(data["characters"], dict):
        # CineForge pose_map.json
        dur, foley = spot_from_pose_map(data, surface=surface)
        sc = soundscape or "room_tone_quiet"
        rm = room_preset or DEFAULT_ROOM_BY_SOUNDSCAPE.get(sc, "small_room")
        manifest: dict[str, Any] = {
            "duration": dur,
            "sample_rate": 48000,
            "channels": 2,
            "soundscape": {"kind": sc, "gain_db": -16.0},
            "room": {"preset": rm, "wet_mix": 0.24},
            "dialogue": [],
            "foley": foley,
            "sfx": [],
            "cinema_fx": [],
            "mastering": {
                "preset": "cinema_stream",
                "target_lufs": -16.0,
                "loudnorm_mode": "two_pass",
                "duck_dialogue_db": -5.5,
            },
            "metadata": {
                "spotted_from": str(p),
                "surface": surface,
                "engine": "soniforge-cineforge-sync",
            },
        }
    elif "bg_clean" in data or "duration" in data:
        manifest = spot_from_shot(p, surface=surface, room_preset=room_preset, soundscape=soundscape)
    else:
        raise ValidationError(
            f"Unrecognized CineForge file '{p}'. Provide a CineForge shot.yaml or pose_map.json."
        )

    if out_manifest is not None:
        dump_manifest(out_manifest, manifest)
    return manifest
