"""Tests for SoniForge strict zero-slacking preflight validator and JSON Schema export."""

from __future__ import annotations

from soniforge.core.validator import export_json_schema, validate_manifest


def test_validator_rejects_banned_single_oscillator_beep() -> None:
    bad_recipe = {
        "name": "lazy_beep",
        "layers": [
            {"role": "body", "generator": "sine", "duration_s": 0.3},
        ],
    }
    rep = validate_manifest(bad_recipe, kind="sfx", check_assets=False)
    assert rep.status == "fail"
    assert any("BANNED single-oscillator" in e for e in rep.errors)


def test_validator_warns_on_single_layer_custom_recipe() -> None:
    thin_recipe = {
        "name": "thin_hit",
        "layers": [
            {"role": "body", "generator": "modal", "duration_s": 0.3},
        ],
    }
    rep = validate_manifest(thin_recipe, kind="sfx", check_assets=False)
    assert rep.status == "warn"
    assert any("at least 2 layers" in w for w in rep.warnings)


def test_validator_catches_machine_gun_repeated_foley() -> None:
    scene = {
        "duration": 3.0,
        "soundscape": "night_city",
        "room": "alley_slapback",
        "foley": [
            {"at": 0.2, "sfx": "footstep_concrete"},
            {"at": 0.6, "sfx": "footstep_concrete"},
            {"at": 1.0, "sfx": "footstep_concrete"},
        ],
    }
    rep = validate_manifest(scene, kind="scene", check_assets=False)
    assert rep.status == "warn"
    assert any("Machine-gun" in w for w in rep.warnings)

    # Adding round-robin variation resolves the warning completely -> PASS!
    for idx, ev in enumerate(scene["foley"]):
        ev["variation"] = idx
    rep_ok = validate_manifest(scene, kind="scene", check_assets=False)
    assert rep_ok.status == "pass"


def test_validator_catches_dry_acoustic_void_and_unducked_dialogue(tmp_path) -> None:
    fake_dlg = tmp_path / "d.wav"
    fake_dlg.write_bytes(b"RIFF")

    dry_scene = {
        "duration": 3.0,
        "foley": [{"at": 0.5, "sfx": "door_wood_slam"}],
    }
    rep_dry = validate_manifest(dry_scene, kind="scene", check_assets=False)
    assert rep_dry.status == "warn"
    assert any("Dry acoustic void" in w for w in rep_dry.warnings)

    unducked = {
        "duration": 3.0,
        "soundscape": "desert_wind",
        "room": "open_desert",
        "dialogue": [{"path": str(fake_dlg), "at": 0.4, "voice_fx": "voice_clean"}],
        "mastering": {"duck_dialogue_db": 0.0},
    }
    rep_ud = validate_manifest(unducked, kind="scene", check_assets=False)
    assert rep_ud.status == "warn"
    assert any("duck_dialogue_db" in w for w in rep_ud.warnings)


def test_validator_typo_suggestions_and_schema_export() -> None:
    typo_scene = {
        "duration": 2.0,
        "soundscape": "desert_wind",
        "room": "open_desert",
        "foley": [{"at": 0.2, "sfx": "footstep_concret"}],  # typo
        "duraton": 2.0,  # unknown key typo
    }
    rep = validate_manifest(typo_scene, kind="scene", check_assets=False)
    assert rep.status == "fail"
    assert any("footstep_concrete" in e for e in rep.errors)
    assert any("duration" in w for w in rep.warnings)

    for kind in ("sfx", "scene", "sequence"):
        sch = export_json_schema(kind)
        assert "$schema" in sch
        assert "properties" in sch
