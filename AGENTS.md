# SoniForge AI Agent Rules (MANDATORY — ZERO SLACKING)

Before producing ANY sound effect (SFX), Foley track, soundscape, dialogue mix, or cinematic soundtrack in this repository (or when paired with CineForge), you **MUST** read and strictly obey [`skills/soniforge/SKILL.md`](skills/soniforge/SKILL.md) and its playbooks in [`skills/soniforge/references/`](skills/soniforge/references/).

## Non-Negotiable Enforcement Summary

1. **AUTONOMOUS SOUND DIRECTION (NO WAITING TO BE TOLD OBVIOUS STEPS)**:
   Whenever the user asks for SFX, Foley, or film audio, you MUST **automatically** execute the full SoniForge pipeline (`presets` discovery → `sync-cineforge` if paired with CineForge → multi-layer YAML manifest → `soniforge validate --strict` → `soniforge render --validate --strict --qa` → visually open and inspect `audio_qa_sheet.png` + `qa_report.json`).
2. **ZERO SYNTHETIC BEEPS OR AD-HOC `np.sin()` HACKS**:
   - NEVER synthesize raw single-sine, square, or sawtooth beeps/sweeps outside SoniForge.
   - Every custom YAML SFX recipe MUST combine **>= 2 distinct acoustic layers** (`transient` + `body` + `tail` / `sub` / `texture`) using physical generators (`modal`, `noise_band`, `granular`, `pitch_drop`, `karplus`, `fm_metal`, `sub_sweep`, `sample`).
3. **ZERO MACHINE-GUN REPETITION**:
   - NEVER repeat the same footstep, punch, or SFX preset 3+ times without deterministic Round-Robin `variation:` indices (`0, 1, 2, ...`) and organic `pitch_jitter_st` / `timbre_jitter` / `gain_jitter_db`.
4. **ZERO DRY ACOUSTIC VOIDS**:
   - Every cinematic scene `>= 2.0s` MUST pair a matching multi-layer `soundscape:` bed AND a physical `room:` impulse response (`alley_slapback`, `wooden_hall`, `stone_cathedral`, `open_desert`, etc.) so Foley and dialogue live inside the same physical space.
5. **ZERO DIALOGUE MASKING**:
   - Whenever `dialogue:` overlaps `soundscape` or `cinema_fx`, MUST enable smooth sidechain ducking (`mastering.duck_dialogue_db <= -4.0`) and match voice processing (`voice_clean`, `voice_cinematic_warm`, `voice_radio`, etc.) with the scene's room send.
6. **FRAME-LOCKED CINEFORGE SYNC & MANDATORY VISUAL AUDIO QA**:
   - NEVER guess footstep or door timestamps manually when a CineForge `pose_map.json` or `shot.yaml` exists — ALWAYS run `soniforge sync-cineforge` (or `cineforge audio-spot`) first.
   - NEVER declare audio finished until `soniforge validate <manifest> --strict` exits `0` AND you have **visually inspected `audio_qa_sheet.png`** (`status == "pass"`, `true_peak_dbtp <= -1.0`, `phase_correlation >= 0.0`, zero clipping).
