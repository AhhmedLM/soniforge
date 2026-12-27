# SoniForge Reference: Joint CineForge + SoniForge Production Pipeline

SoniForge works **standalone** AND as a **native optional plugin** inside [`CineForge`](https://github.com/AhhmedLM/cineforge) (`v8.1+`).

## 1. Two Ways to Pair SoniForge with CineForge

### Mode A: Dedicated Spotted Audio Manifest (Recommended for Complex Shots & Films)
1. Finish CineForge 3D staging & pose alignment (`pose_timeline.yaml` → `pose-dedup` → `sprite-align` → `shot.yaml`).
2. Automatically extract exact footstep timestamps (`feet_contact` rising edges), velocity-driven gait intensity, character screen-X stereo panning, `HingedPlane` door swings/slams, and character dialogue tracks:
   ```bash
   soniforge sync-cineforge shot.yaml --out work/audio_manifest.yaml \
     --surface concrete --room alley_slapback --soundscape night_city
   # Equivalent command via CineForge CLI:
   cineforge audio-spot shot.yaml --out work/audio_manifest.yaml \
     --surface concrete --room alley_slapback --soundscape night_city
   ```
3. Enhance `work/audio_manifest.yaml` with story-driven `sfx:` (weapon draws, impacts, thunder), `cinema_fx:` (risers, sub-booms), and `voice_fx:` chains.
4. Strictly validate and visually inspect the audio mix BEFORE video muxing:
   ```bash
   soniforge validate work/audio_manifest.yaml --strict
   soniforge render work/audio_manifest.yaml --out work/mix_preview.wav --stems-dir work/stems --validate --strict --qa
   # Visually open work/mix_preview_qa/audio_qa_sheet.png!
   ```
5. Reference the manifest directly in CineForge `shot.yaml`:
   ```yaml
   audio:
     soniforge_manifest: work/audio_manifest.yaml
     channels: 2
     loudnorm_mode: two_pass
     target_lufs: -16.0
   ```
6. Render & verify both video and audio QA:
   ```bash
   cineforge validate shot.yaml --strict
   cineforge render shot.yaml --out out/shot_01.mp4 --validate --qa
   soniforge qa out/shot_01.mp4 --out-dir out/shot_01_audio_qa --target-lufs -16.0
   ```

### Mode B: Inline Procedural SFX & Soundscape Directly Inside CineForge `shot.yaml`
For quick shots when `soniforge` is installed alongside `cineforge`:
```yaml
audio:
  channels: 2
  sample_rate: 48000
  soundscape: desert_wind
  room_preset: open_desert
  room_mix: 0.22
  voice_fx: voice_cinematic_warm
  loudnorm_mode: two_pass
  target_lufs: -16.0
  foley_events:
    - {at: 0.18, sfx: footstep_sand, params: {gait: walk}, pan: -0.35, variation: 0, pitch_jitter_st: 0.45, gain_db: -4.0}
    - {at: 0.68, sfx: footstep_sand, params: {gait: walk}, pan: -0.10, variation: 1, pitch_jitter_st: 0.45, gain_db: -4.2}
    - {at: 1.18, sfx: footstep_sand, params: {gait: walk}, pan: 0.15, variation: 2, pitch_jitter_st: 0.45, gain_db: -3.8}
  sfx_tracks:
    - {at: 1.65, sfx: sword_unsheathe, pan: 0.20, gain_db: -2.0}
    - {at: 2.00, sfx: sub_boom, gain_db: -4.0}
```

## 2. Multi-Shot Film Assembly (Zero Double-Loudnorm)
When assembling multiple shots via `cineforge assemble sequence.yaml`:
- CineForge automatically sets `shot_cfg.audio.skip_loudnorm = True` on per-shot renders so SoniForge mixes cleanly without double compression, then applies ONE unified 2-pass `-16 LUFS` master across the full film!
- Use `soundscape_spans:` in `sequence.yaml` for continuous multi-layer ambience bridging cuts cleanly without abrupt ambient drops!
- Always run `soniforge qa out/final_film.mp4 --out-dir out/final_audio_qa --target-lufs -16.0` after `cineforge assemble` and inspect `audio_qa_sheet.png`.
