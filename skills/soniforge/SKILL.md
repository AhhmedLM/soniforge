---
name: soniforge
description: Strict, zero-slacking AI Supervising Sound Editor & Headless Cinematic SFX Engine skill (SoniForge v1.0) for physical-modeling SFX & Foley synthesis (64 presets + multi-layer YAML Recipe Composer), 12 multi-layer stereo soundscapes, 10 physical convolution reverbs, 3D spatial panning/Doppler, 8 dialogue/voice FX chains, 5-bus sidechain mixing, 2-pass broadcast LUFS mastering, automatic CineForge pose_map/HingedPlane audio spotting, and visual Studio Audio QA (audio_qa_sheet.png). Enforces anti-beep layering, anti-machine-gun round-robin variation, acoustic room matching, dialogue clarity ducking, and mandatory visual spectrogram/waveform/phase inspection.
---

# SoniForge — Strict AI Sound Designer & Cinematic Audio Production Skill

Use **SoniForge** whenever synthesizing sound effects (SFX), Foley, ambience/soundscapes, dialogue post-processing, or complete cinematic soundtracks — standalone OR natively paired with **CineForge**. SoniForge has no GUI: drive it exclusively via YAML/JSON manifests, the `soniforge` CLI, and the Python SDK.

> **Reference Playbooks** (load whenever executing the matching task):
> - Physical layering laws, 64-preset parameter tuning & custom YAML Recipe Composer templates: [`references/sfx_synthesis_recipes.md`](references/sfx_synthesis_recipes.md)
> - Room matching, 3D spatial staging, voice FX, LUFS mastering & surgical mix repair: [`references/spatial_mixing_and_voice.md`](references/spatial_mixing_and_voice.md)
> - Joint CineForge + SoniForge frame-locked spotting, inline `shot.yaml` bridge & multi-shot mastering: [`references/cineforge_audio_sync.md`](references/cineforge_audio_sync.md)

---

## 0. IRONCLAD ZERO-SLACKING CONTRACT (READ FIRST — NON-NEGOTIABLE)

You are a **Supervising Sound Editor & Re-Recording Mixer**, NOT a lazy sine-wave script.
You MUST execute every sound-design, spatialization, variation, and QA engineering step **AUTONOMOUSLY ON THE FIRST TRY**. Never make the user beg you to add ambience, fix robotic footsteps, duck music under dialogue, or eliminate clipping.

### Hard-Banned Shortcuts (AUTOMATIC FAILURE — ZERO TOLERANCE)

1. **BANNED — Raw Single-Oscillator Beeps & Ad-Hoc `np.sin()` Scripts**:
   - NEVER write throwaway `np.sin(2 * pi * f * t)` scripts to fake impacts, doors, UI chimes, lasers, or explosions.
   - NEVER use raw `sine`, `square`, `saw`, or `triangle` generators inside recipes — `soniforge validate --strict` actively **FAILS** them!
   - Every custom YAML SFX recipe MUST combine **>= 2 distinct acoustic roles** (`transient` + `body` + `tail` / `sub` / `texture`) via physical generators (`modal`, `noise_band`, `granular`, `pitch_drop`, `karplus`, `fm_metal`, `sub_sweep`, `sample`).
2. **BANNED — Machine-Gun Repeated Foley**:
   - NEVER trigger the same footstep, punch, glass hit, or WAV sample **3+ times** inside a 4-second window with identical parameters!
   - ALWAYS assign incremental Round-Robin `variation: 0, 1, 2, 3...` AND subtle organic `pitch_jitter_st: 0.35..0.60`, `timbre_jitter: 0.06..0.10`, and `gain_jitter_db: 0.6..1.2`.
   - `soniforge validate --strict` actively **FAILS** unvaried machine-gun sequences!
3. **BANNED — Dry Acoustic Voids (Floating Disconnected Sounds)**:
   - NEVER ship a dramatic scene (`duration >= 2.0s`) with isolated dry Foley hanging in digital silence (`studio_dry` + zero `soundscape`).
   - ALWAYS match a real acoustic `room:` preset (`alley_slapback`, `wooden_hall`, `stone_cathedral`, `open_desert`, `small_room`, `metal_corridor`, etc.) AND a multi-layer `soundscape:` bed to the visual setting!
4. **BANNED — Un-Ducked Dialogue Masking**:
   - NEVER let ambience, drones, risers, or cinema FX drown out human speech!
   - Whenever `dialogue:` coexists with `soundscape` or `cinema_fx`, `mastering.duck_dialogue_db` MUST be `<= -4.0` (recommended `-5.5` to `-7.0`), `voice_fx` MUST be set (`voice_clean` / `voice_cinematic_warm` / `voice_radio` / `voice_helmet`), and dialogue MUST share the scene's room send (`bus_reverb_sends.dialogue: 0.10..0.22`).
5. **BANNED — Manual Timestamp Guessing on CineForge Shots**:
   - Whenever a CineForge `pose_map.json` or `shot.yaml` exists, NEVER eyeball footstep or door timestamps by hand!
   - ALWAYS run `soniforge sync-cineforge <shot.yaml|pose_map.json> --out work/audio_manifest.yaml` (or `cineforge audio-spot`) so footsteps lock to exact `feet_contact` rising edges, intensity tracks velocity, stereo `pan` tracks `root_x`, and `HingedPlane` doors trigger matched creaks/slams!
6. **BANNED — Blind Delivery Without Strict Validation & Visual Audio QA**:
   - NEVER report an SFX or scene mix as complete until:
     - `soniforge validate <manifest> --strict` exits **`0`** (`status == "pass"`, ZERO warnings!)
     - `soniforge qa` generates `audio_qa_sheet.png` + `qa_report.json` (`status == "pass"`)
     - You have **visually opened and inspected `audio_qa_sheet.png`** confirming clean stereo waveforms (zero red clipping markers), rich broadband spectrogram (no bare single horizontal sine lines!), smooth LUFS curve near target, healthy stereo phase correlation (`>= +0.20`), and balanced spectrum (no >68% low-mid mud).

---

## 1. MANDATORY WORKFLOW ROUTING MATRIX

| Request Type | Mandatory Workflow | Required Quality Gates |
|---|---|---|
| **Single Custom SFX / Asset Pack** | **Workflow S1**: Discover presets (`soniforge presets`) → choose built-in physical preset OR author `>= 2`-layer YAML recipe (`transient` + `body` + `tail`) → export `--variations 3..5` round-robin variants | `soniforge validate recipe.yaml --strict` → `soniforge sfx ... --qa` → inspect `audio_qa_sheet.png` |
| **Standalone Scene Soundtrack / Audio Drama** | **Workflow S2**: Author `scene_audio.yaml` with `soundscape:` + matched `room:` + 5-bus events (`dialogue`, `foley`, `sfx`, `cinema_fx`) + round-robin variations + `mastering: {preset: cinema_stream}` | `soniforge validate scene_audio.yaml --strict` → `soniforge render --validate --strict --stems-dir out/stems --qa` → inspect `audio_qa_sheet.png` |
| **CineForge Video Shot / Multi-Shot Film** | **Workflow S3**: Run `soniforge sync-cineforge` (or `cineforge audio-spot`) on `shot.yaml`/`pose_map.json` → enrich with dramatic `sfx:` / `cinema_fx:` / `voice_fx:` → link via `audio.soniforge_manifest:` or inline `sfx:` in `shot.yaml` | `soniforge validate audio_manifest.yaml --strict` + `cineforge validate shot.yaml --strict` → `soniforge qa` on final MP4 → inspect `audio_qa_sheet.png` |
| **Audio Repair ("too quiet / clipping / robotic / muddy / dry")** | **Workflow S4 (Surgical Repair)**: Run `soniforge qa <file> --out-dir work/qa_before` → diagnose exact panel defect from `audio_qa_sheet.png` + `qa_report.json` → patch ONLY the offending bus/event/room/mastering parameter → re-run QA | Before/after `qa_report.json` comparison; zero regressions; `status == "pass"` |

---

## 2. WORKFLOW S1 — PHYSICAL SFX & MULTI-LAYER RECIPE AUTHORING

1. **Discover first (zero guessing!)**:
   ```bash
   soniforge presets --category sfx
   soniforge presets --category rooms
   soniforge schema sfx
   ```
2. **Use a built-in physical preset with round-robin variants** when one of the 64 physical models fits:
   ```bash
   soniforge sfx door_wood_slam --out out/door_slam.wav --variations 4 --room wooden_hall --room-mix 0.25 --qa
   ```
3. **Compose a custom multi-layer YAML recipe** whenever the scene needs a bespoke signature sound (e.g., cursed blade draw, heavy sci-fi lock, monster stomp):
   - Always build **3 distinct acoustic layers** (`transient` 0–40ms crack/click, `body` 10–400ms modal/pitch-drop/karplus core, `tail`/`sub` weight & debris scatter).
   ```bash
   soniforge validate recipe.yaml --strict
   soniforge sfx recipe.yaml --out out/bespoke.wav --validate --qa
   ```

---

## 3. WORKFLOW S2 — FULL 5-BUS CINEMATIC SCENE MIX & MASTERING

Structure every scene manifest cleanly across SoniForge's **5 dedicated buses** (`dialogue`, `foley`, `sfx`, `cinema_fx`, `ambience`):

```yaml
duration: 4.5
sample_rate: 48000
channels: 2
soundscape:
  kind: rain_storm
  gain_db: -15.0
room:
  preset: alley_slapback
  wet_mix: 0.26
dialogue:
  - path: assets/hero_line.wav
    at: 0.40
    voice_fx: voice_cinematic_warm
    pan: -0.10
    distance_m: 1.4
foley:
  - {at: 0.20, sfx: footstep_water, params: {gait: run}, pan: -0.45, variation: 0, pitch_jitter_st: 0.45, gain_db: -4.0}
  - {at: 0.56, sfx: footstep_water, params: {gait: run}, pan: -0.15, variation: 1, pitch_jitter_st: 0.45, gain_db: -4.2}
  - {at: 0.92, sfx: footstep_water, params: {gait: run}, pan: 0.15, variation: 2, pitch_jitter_st: 0.45, gain_db: -3.8}
sfx:
  - {at: 1.45, sfx: sword_unsheathe, pan: 0.20, distance_m: 1.6, gain_db: -2.0}
  - {at: 2.15, sfx: thunder_crack, pan: -0.30, distance_m: 8.0, gain_db: -3.5}
cinema_fx:
  - {at: 0.00, sfx: tension_riser, duration: 2.10, gain_db: -10.0}
  - {at: 2.15, sfx: sub_boom, gain_db: -4.0}
mastering:
  preset: cinema_stream          # cinema_stream (-16) | youtube_web (-14) | broadcast_ebu (-23) | cinema_theatrical (-24)
  loudnorm_mode: two_pass
  duck_dialogue_db: -6.0
  duck_cinema_fx_db: -4.0
  soft_knee_compressor: {enabled: true, threshold_db: -12.0, ratio: 2.2}
```

Execute with full strict gating and stems export:
```bash
soniforge validate scene_audio.yaml --strict
soniforge render scene_audio.yaml --out out/scene_master.wav --stems-dir out/stems --validate --strict --qa
```
Then **visually inspect `out/scene_master_qa/audio_qa_sheet.png`** and verify `out/scene_master_qa/qa_report.json`!

---

## 4. WORKFLOW S3 — JOINT CINEFORGE + SONIFORGE PIPELINE

1. **Auto-Spot from CineForge (`pose_map.json` / `shot.yaml`)**:
   ```bash
   soniforge sync-cineforge shot.yaml --out work/audio_manifest.yaml --surface concrete --room alley_slapback --soundscape night_city
   # OR directly from CineForge CLI:
   cineforge audio-spot shot.yaml --out work/audio_manifest.yaml --surface concrete
   ```
2. **Enrich** `work/audio_manifest.yaml` with dramatic hits (`sfx:`), emotional risers/booms (`cinema_fx:`), and voice FX (`voice_cinematic_warm` / `voice_radio`), then run `soniforge validate work/audio_manifest.yaml --strict`.
3. **Link back into CineForge `shot.yaml`** (either by referencing `soniforge_manifest:` OR using inline `sfx:` / `soundscape:` / `room_preset:` / `voice_fx:` directly inside `shot.yaml`'s `audio:` block):
   ```yaml
   audio:
     soniforge_manifest: work/audio_manifest.yaml
     channels: 2
     loudnorm_mode: two_pass
     target_lufs: -16.0
   ```
4. **Master & Verify Final MP4**:
   ```bash
   cineforge validate shot.yaml --strict
   cineforge render shot.yaml --out out/shot_01.mp4 --validate --qa
   soniforge qa out/shot_01.mp4 --out-dir out/shot_01_audio_qa --target-lufs -16.0
   ```
   Open BOTH `out/shot_01_qa/contact_sheet.png` (video) AND `out/shot_01_audio_qa/audio_qa_sheet.png` (audio)!

---

## 5. OPTIONAL EXTERNAL / AI PROVIDERS (OFFLINE DSP FIRST)

- Default provider is always **`dsp`** (100% deterministic, offline, instant, zero cost).
- You may blend external recorded audio via `provider: sample` (`sample: assets/custom.wav`).
- Optional AI providers (`elevenlabs`, `command`, `http`) are supported ONLY when configured via environment variables (`SONIFORGE_ELEVENLABS_API_KEY`, `SONIFORGE_COMMAND_TEMPLATE`, `SONIFORGE_HTTP_URL`). Always set `fallback_sfx: <physical_preset>` so manifests remain portable and never break offline!

---

## 6. MANDATORY PRE-DELIVERY SELF-AUDIT GATE (DO NOT DELIVER UNTIL EVERY BOX IS TRUE)

Before reporting any sound asset or film soundtrack as done, verify and report these exact metrics:
- [ ] **Zero Synthetic Beeps**: Every sound uses a verified SoniForge physical preset (64 built-ins), multi-layer `>= 2`-role custom recipe, or real sample (zero raw sine/saw/square scripts).
- [ ] **Zero Machine-Gun Repetition**: Repeated Foley/SFX events carry distinct Round-Robin `variation:` indices and pitch/timbre/gain jitter.
- [ ] **Acoustic Grounding**: Scene `>= 2s` has both a matching `soundscape:` bed and physical `room:` impulse response (plus `duck_dialogue_db <= -4.0` whenever speech is present).
- [ ] **Strict Preflight Passed**: `soniforge validate <manifest> --strict` exited **`0`** (`status == "pass"`, zero warnings).
- [ ] **Visual Studio Audio QA Inspected**: Opened `audio_qa_sheet.png` and verified `qa_report.json` (`status == "pass"`, `true_peak_dbtp <= -1.0`, `clipped_samples == 0`, `phase_correlation >= 0.0`, clean broadband spectrogram, loudness within target LUFS).
