"""End-to-end SoniForge v1.0 rendering pipelines for single SFX assets, full scenes, and multi-scene sequences."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .core.audio_io import ensure_channels, load_audio, write_audio
from .core.config import load_manifest, parse_scene_audio
from .core.types import (
    AudioQAReport,
    CustomRecipeSpec,
    RenderSceneResult,
    RoomConfig,
    SceneAudioConfig,
    SequenceAudioConfig,
    SFXEventSpec,
)
from .mix.mastering import master_audio_file, resolve_mastering_targets
from .mix.mixer import mix_scene_buses
from .providers.base import ProviderRegistry, resolve_event_audio
from .qa.visualizer import inspect_audio
from .soundscape.generator import generate_soundscape_spans
from .spatial.acoustics import apply_room_reverb
from .synth.primitives import normalize_peak


def render_sfx(
    spec: CustomRecipeSpec,
    out_path: str | Path,
    qa_dir: str | Path | None = None,
    registry: ProviderRegistry | None = None,
) -> dict[str, Any]:
    """
    Render a single SFX preset or multi-layer custom YAML recipe to disk.
    If `spec.variations > 1`, exports round-robin variants `<stem>_v01.wav`, `<stem>_v02.wav`, ...
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_vars = max(1, int(spec.variations))
    outputs: list[str] = []
    qa_reports: list[AudioQAReport] = []

    for v in range(n_vars):
        var_idx = int(spec.variation) + v
        ev = SFXEventSpec(
            sfx=spec.sfx,
            recipe=spec if spec.layers else None,
            provider=spec.provider,
            prompt=spec.prompt,
            fallback_sfx=spec.fallback_sfx,
            strict_provider=spec.strict_provider,
            duration=spec.duration,
            params=spec.params,
            pitch_jitter_st=spec.pitch_jitter_st,
            timbre_jitter=spec.timbre_jitter,
            gain_jitter_db=spec.gain_jitter_db,
            variation=var_idx,
            seed=spec.seed,
            label=spec.name,
        )
        sig = resolve_event_audio(ev, sr=spec.sample_rate, event_index=v, registry=registry)
        if spec.room_preset and spec.room_preset.strip().lower() != "studio_dry" and spec.room_mix > 1e-4:
            sig = apply_room_reverb(
                sig,
                RoomConfig(preset=spec.room_preset, wet_mix=spec.room_mix),
                sr=spec.sample_rate,
                keep_length=False,
            )
        sig = normalize_peak(sig, target_dbfs=spec.normalize_peak_dbfs)
        sig = ensure_channels(sig, spec.channels)

        target = out_p if n_vars == 1 else out_p.with_name(f"{out_p.stem}_v{v + 1:02d}{out_p.suffix or '.wav'}")
        written = write_audio(target, sig, sr=spec.sample_rate)
        outputs.append(str(written))

        if qa_dir is not None and v == 0:
            rep = inspect_audio(written, out_dir=qa_dir, target_lufs=None)
            qa_reports.append(rep)

    return {
        "outputs": outputs,
        "variations": n_vars,
        "sample_rate": spec.sample_rate,
        "channels": spec.channels,
        "qa_report": qa_reports[0] if qa_reports else None,
    }


def render_scene(
    cfg: SceneAudioConfig,
    out_path: str | Path,
    stems_dir: str | Path | None = None,
    qa_dir: str | Path | None = None,
    registry: ProviderRegistry | None = None,
) -> RenderSceneResult:
    """Render a full 5-bus cinematic SceneAudioConfig with mastering, optional stems export, and Visual Audio QA."""
    mix_res = mix_scene_buses(cfg, registry=registry)
    written = master_audio_file(mix_res.master, sr=cfg.sample_rate, out_path=out_path, mastering=cfg.mastering)

    stem_paths: dict[str, str] = {}
    sdir = stems_dir or cfg.export_stems_dir
    if sdir is not None:
        sd = Path(sdir)
        sd.mkdir(parents=True, exist_ok=True)
        for sname, sbuf in mix_res.stems.items():
            if float(np.max(np.abs(sbuf))) > 1e-6 or sname in ("dialogue", "foley", "sfx", "ambience"):
                sp = write_audio(sd / f"{sname}.wav", sbuf, sr=cfg.sample_rate, output_format="wav24")
                stem_paths[sname] = str(sp)

    qa_rep: AudioQAReport | None = None
    if qa_dir is not None:
        target_lufs, _, _ = resolve_mastering_targets(cfg.mastering)
        qa_rep = inspect_audio(
            written,
            out_dir=qa_dir,
            target_lufs=None if cfg.mastering.skip_loudnorm or cfg.mastering.loudnorm_mode == "off" else target_lufs,
            jump_warn_db=cfg.mastering.dynamic_jump_warn_db,
        )

    return RenderSceneResult(
        output_path=str(written),
        duration_s=cfg.duration,
        sample_rate=cfg.sample_rate,
        channels=cfg.channels,
        event_count=mix_res.event_count,
        stem_paths=stem_paths,
        qa_report=qa_rep,
    )


def render_sequence(
    seq_cfg: SequenceAudioConfig,
    out_path: str | Path,
    qa_dir: str | Path | None = None,
    registry: ProviderRegistry | None = None,
) -> RenderSceneResult:
    """Assemble multiple audio scenes with hard cuts or crossfades, continuous soundscape spans, and single mastering."""
    sr = int(seq_cfg.sample_rate)
    segments: list[tuple[np.ndarray, str, float]] = []
    total_events = 0

    for idx, entry in enumerate(seq_cfg.scenes):
        trans = str(entry.get("transition", "cut")).strip().lower()
        tdur = float(entry.get("transition_dur", 0.45)) if trans != "cut" else 0.0
        if entry.get("manifest"):
            mpath = Path(entry["manifest"])
            sc_cfg = parse_scene_audio(load_manifest(mpath), base_dir=mpath.parent)
            sc_cfg.sample_rate = sr
            sc_cfg.channels = seq_cfg.channels
            if seq_cfg.room is not None and sc_cfg.room.preset == "studio_dry":
                sc_cfg.room = seq_cfg.room
            mix_r = mix_scene_buses(sc_cfg, registry=registry)
            seg = ensure_channels(mix_r.master, 2)
            total_events += mix_r.event_count
        elif entry.get("audio"):
            seg, _ = load_audio(entry["audio"], target_sr=sr, channels=2)
            total_events += 1
        else:
            raise ValueError(f"Sequence scene #{idx + 1} must define 'manifest' or 'audio'")
        segments.append((seg.astype(np.float32), trans, tdur))

    # Concatenate with optional linear equal-power crossfades
    combined = segments[0][0].copy()
    for seg, trans, tdur in segments[1:]:
        xf = int(round(tdur * sr)) if trans == "crossfade" and tdur > 0.03 else 0
        xf = min(xf, combined.shape[0] // 2, seg.shape[0] // 2)
        if xf > 4:
            u = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
            fade_out = np.cos(0.5 * np.pi * u)
            fade_in = np.sin(0.5 * np.pi * u)
            overlap = combined[-xf:] * fade_out + seg[:xf] * fade_in
            combined = np.concatenate([combined[:-xf], overlap, seg[xf:]], axis=0)
        else:
            combined = np.concatenate([combined, seg], axis=0)

    total_dur = combined.shape[0] / float(sr)
    if seq_cfg.soundscape_spans:
        bed = generate_soundscape_spans(total_dur, seq_cfg.soundscape_spans, sr=sr)
        n_m = min(combined.shape[0], bed.shape[0])
        combined[:n_m] += bed[:n_m]

    final_buf = ensure_channels(combined, seq_cfg.channels)
    written = master_audio_file(final_buf, sr=sr, out_path=out_path, mastering=seq_cfg.mastering)

    qa_rep: AudioQAReport | None = None
    if qa_dir is not None:
        target_lufs, _, _ = resolve_mastering_targets(seq_cfg.mastering)
        qa_rep = inspect_audio(written, out_dir=qa_dir, target_lufs=target_lufs)

    return RenderSceneResult(
        output_path=str(written),
        duration_s=round(total_dur, 3),
        sample_rate=sr,
        channels=seq_cfg.channels,
        event_count=total_events,
        stem_paths={},
        qa_report=qa_rep,
    )
