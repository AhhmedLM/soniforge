"""End-to-end CLI tests and CineForge pose_map / shot.yaml / HingedPlane auto-spotting tests."""

from __future__ import annotations

import json
from pathlib import Path

from soniforge.bridge.cineforge_sync import spot_from_cineforge
from soniforge.cli import main as cli_main
from soniforge.core.config import dump_manifest
from soniforge.core.validator import validate_manifest


def test_cli_init_presets_schema_sfx_and_render(tmp_path: Path, capsys) -> None:
    assert cli_main(["presets", "--category", "sfx"]) == 0
    out_pre = json.loads(capsys.readouterr().out)
    assert out_pre["sfx_count"] == 64

    assert cli_main(["schema", "scene"]) == 0
    out_sch = json.loads(capsys.readouterr().out)
    assert "duration" in out_sch["required"]

    proj = tmp_path / "starter"
    assert cli_main(["init", str(proj)]) == 0
    _ = capsys.readouterr()
    assert (proj / "sfx_recipe.yaml").exists()
    assert (proj / "scene_audio.yaml").exists()

    # Starter templates MUST pass strict validation out of the box!
    assert cli_main(["validate", str(proj / "sfx_recipe.yaml"), "--strict"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["validate", str(proj / "scene_audio.yaml"), "--strict"]) == 0
    _ = capsys.readouterr()

    # Render single SFX preset with 2 round-robin variations + QA
    out_sfx = tmp_path / "slam.wav"
    assert cli_main(["sfx", "door_wood_slam", "--out", str(out_sfx), "--variations", "2", "--qa"]) == 0
    sfx_res = json.loads(capsys.readouterr().out)
    assert len(sfx_res["outputs"]) == 2
    assert Path(sfx_res["qa_sheet"]).exists()

    # Render full starter scene with stems + QA
    out_scene = tmp_path / "scene.wav"
    assert (
        cli_main(
            [
                "render",
                str(proj / "scene_audio.yaml"),
                "--out",
                str(out_scene),
                "--stems-dir",
                str(tmp_path / "stems"),
                "--validate",
                "--strict",
                "--qa",
            ]
        )
        == 0
    )
    ren_res = json.loads(capsys.readouterr().out)
    assert Path(ren_res["output_path"]).exists()
    assert Path(ren_res["qa_sheet"]).exists()


def test_cineforge_sync_spots_footsteps_hinged_door_and_passes_strict(tmp_path: Path, capsys) -> None:
    # Build synthetic CineForge pose_map.json + shot.yaml with HingedPlane door
    frames = []
    for fi in range(48):
        phase = fi % 12
        frames.append(
            {
                "frame": fi,
                "time_s": round(fi / 24.0, 4),
                "root_x": 200.0 + fi * 28.0,
                "foot_y": 920.0,
                "feet_contact": {
                    "left": phase in (0, 1, 2, 3),
                    "right": phase in (6, 7, 8, 9),
                },
            }
        )
    pm_path = dump_manifest(
        tmp_path / "pose_map.json",
        {
            "schema_version": "8.0",
            "fps": 24,
            "total_frames": 48,
            "resolution": [1920, 1080],
            "characters": {"runner": {"unique_pose_count": 8, "frames": frames}},
        },
    )
    shot_path = dump_manifest(
        tmp_path / "shot.yaml",
        {
            "duration": 2.0,
            "bg_clean": "bg.png",
            "width": 1920,
            "height": 1080,
            "characters": [{"name": "runner", "pose_map": pm_path.name, "z_depth": 1.0}],
            "props": [
                {
                    "name": "heavy_metal_door",
                    "image": "door.png",
                    "hinged": {
                        "mode": "quad_morph",
                        "start_quad": [[1200, 200], [1500, 200], [1500, 900], [1200, 900]],
                        "keyframes": {"progress": [{"t": 0.3, "v": 0.0}, {"t": 1.4, "v": 1.0}]},
                    },
                }
            ],
            "audio": {"ambience_kind": "night_air"},
        },
    )

    out_manifest = tmp_path / "spotted.yaml"
    assert (
        cli_main(
            [
                "sync-cineforge",
                str(shot_path),
                "--out",
                str(out_manifest),
                "--surface",
                "concrete",
            ]
        )
        == 0
    )
    sync_res = json.loads(capsys.readouterr().out)
    assert sync_res["foley_events_spotted"] >= 6
    assert sync_res["sfx_events_spotted"] >= 2  # metal door slide + latch

    # Spotted manifest MUST immediately pass strict validation with ZERO warnings!
    rep = validate_manifest(out_manifest, kind="scene")
    assert rep.status == "pass", f"Expected pass, got {rep}"

    # Verify direct Python API on pose_map.json as well
    m_pm = spot_from_cineforge(pm_path, surface="gravel")
    assert len(m_pm["foley"]) >= 6
    assert all(e["sfx"] in ("footstep_gravel", "cloth_rustle") for e in m_pm["foley"])
