"""Example: Auto-spot a synthetic CineForge pose_map.json, validate strictly, render, and produce Visual QA."""

from __future__ import annotations

import json
from pathlib import Path

from soniforge import (
    dump_manifest,
    parse_scene_audio,
    render_scene,
    spot_from_cineforge,
    validate_manifest,
)


def run_demo(out_dir: str | Path = "out/cineforge_sync_demo") -> dict[str, object]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Synthetic 24fps CineForge pose_map.json with 4 footstep contacts moving left -> right
    frames = []
    for fi in range(60):
        t = fi / 24.0
        phase = (fi % 16)
        left_contact = phase in (0, 1, 2, 3, 4)
        right_contact = phase in (8, 9, 10, 11, 12)
        frames.append(
            {
                "frame": fi,
                "time_s": round(t, 4),
                "root_x": 320.0 + fi * 21.0,
                "foot_y": 930.0,
                "feet_contact": {"left": left_contact, "right": right_contact},
            }
        )
    pose_map = {
        "schema_version": "8.0",
        "fps": 24,
        "total_frames": 60,
        "resolution": [1920, 1080],
        "characters": {"runner": {"unique_pose_count": 8, "frames": frames}},
    }
    pm_path = dump_manifest(root / "pose_map.json", pose_map)
    manifest_path = root / "spotted_audio.yaml"
    manifest = spot_from_cineforge(
        pm_path,
        out_manifest=manifest_path,
        surface="concrete",
        room_preset="alley_slapback",
        soundscape="night_city",
    )

    vrep = validate_manifest(manifest_path, kind="scene")
    assert vrep.status == "pass", f"Unexpected validation report: {vrep}"

    cfg = parse_scene_audio(manifest, base_dir=root)
    res = render_scene(
        cfg,
        out_path=root / "spotted_master.wav",
        stems_dir=root / "stems",
        qa_dir=root / "qa",
    )
    return {
        "manifest": str(manifest_path),
        "output": res.output_path,
        "events": res.event_count,
        "qa_status": res.qa_report.status if res.qa_report else None,
        "qa_sheet": res.qa_report.qa_sheet_path if res.qa_report else None,
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
