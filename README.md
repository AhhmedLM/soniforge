# SoniForge v1.0

**Headless AI-native cinematic SFX, Foley, Soundscape, 3D Acoustics, Voice FX & Mastering engine** — built to stand alone OR pair natively with [**CineForge**](https://github.com/AhhmedLM/cineforge).

SoniForge gives AI agents and developers a deterministic, zero-slacking sound-design studio driven entirely through YAML/JSON manifests, structured JSON CLI commands, and a clean Python SDK — with **zero mandatory cloud API keys or heavy GPU models** (pure `NumPy` + `SciPy` + `Pillow` + `PyYAML` + `FFmpeg`).

---

## Core Capabilities

- **Physical Modeling & Multi-Layer DSP SFX Engine (64 Built-in Presets)**:
  - **Footsteps & Human Foley (13)**: 7 physical ground surfaces (`concrete`, `gravel`, `wood`, `metal`, `sand`, `water`, `snow`) with two-stage heel-toe physics & gait scaling (`sneak | walk | jog | run | sprint`), plus `cloth_rustle`, `cloth_whoosh`, `leather_creak`, `heartbeat`, `breath_gasp`, `body_land_heavy`.
  - **Doors, Architecture & Mechanics (10)**: `door_wood_creak`, `door_wood_slam`, `door_metal_clang`, `door_metal_slide`, `door_latch_click`, `stone_grind`, `stone_slab_impact`, `chain_rattle`, `lever_pull`, `gear_clockwork`.
  - **Combat, Weapons & Destruction (14)**: `punch_body`, `punch_heavy`, `slap_sharp`, `sword_unsheathe`, `sword_clash`, `sword_whoosh`, `arrow_release`, `arrow_impact`, `shield_block`, `glass_shatter`, `wood_splinter`, `body_fall`, `explosion_cinematic`, `gunshot_cinematic`.
  - **Nature & Weather (9)**: `thunder_crack`, `thunder_rumble`, `fire_crackle`, `water_splash`, `water_drip`, `wind_gust`, `rock_tumble`, `leaves_rustle`, `ice_crack`.
  - **Cinematic Transitions & Tension (10)**: `sub_boom`, `cinematic_braam`, `tension_riser`, `reverse_suck`, `whoosh_fast`, `whoosh_heavy`, `stinger_dark`, `drone_ominous`, `drone_ethereal`, `impact_trailer`.
  - **Sci-Fi, Magic & Tactile UI (8)**: `laser_blast`, `energy_charge`, `portal_hum`, `sci_fi_door`, `ui_confirm`, `ui_alert`, `magic_shimmer`, `electric_arc`.
- **Declarative YAML Custom Recipe Composer**: Author bespoke multi-layer SFX (`transient` + `body` + `sub` + `tail` + `texture`) directly in YAML using physical generators (`modal`, `noise_band`, `granular`, `pitch_drop`, `karplus`, `fm_metal`, `sub_sweep`, `sample`) — zero throwaway Python scripts!
- **12 Multi-Layer Stereo Soundscapes**: Chunked overlap-add environments with organic stereo micro-detail scatter (`desert_wind`, `night_city`, `rain_storm`, `hearth_interior`, `forest_day`, `dungeon_cavern`, `ocean_shore`, `cyberpunk_alley`, `battlefield_distant`, `spaceship_bridge`, `room_tone_quiet`, `high_wind`).
- **3D Spatial Acoustics & 10 Convolution Reverbs**: Synthetic physical Room Impulse Responses (`studio_dry`, `small_room`, `wooden_hall`, `stone_cathedral`, `alley_slapback`, `canyon_echo`, `metal_corridor`, `open_desert`, `underwater`, `helmet_interior`), FFT convolution, equal-power panning, ITD micro-delay, atmospheric distance attenuation, Doppler shift, and keyframed motion.
- **8 Dialogue & Voice FX Chains**: `voice_clean`, `voice_cinematic_warm`, `voice_radio`, `voice_phone`, `voice_megaphone`, `voice_helmet`, `voice_intercom`, `voice_ghost` with de-esser and shared room matching.
- **5-Bus Console Mixer, Stems & Broadcast Mastering**: `dialogue`, `foley`, `sfx`, `cinema_fx`, `ambience` buses with automatic dialogue sidechain ducking, soft-knee glue compression, 4x true-peak limiting, 2-pass linear FFmpeg loudnorm (`cinema_stream -16 LUFS`, `youtube_web -14 LUFS`, `broadcast_ebu -23 LUFS`, `cinema_theatrical -24 LUFS`), isolated 24-bit stems export, and WAV16/WAV24/WAV32F/FLAC/AAC/MP3 output.
- **Pluggable Provider Architecture (`soniforge.providers`)**: Offline `dsp` (default), external `sample` files, optional `elevenlabs` REST adapter with SHA-256 disk caching, and extensible `command` / `http` hooks (for local AudioGen / Stable Audio Open) with graceful DSP fallback.
- **Strict Zero-Slacking Preflight & Visual Studio Audio QA**:
  - `soniforge validate --strict` actively rejects raw single-oscillator beeps, 1-layer recipes, machine-gun repeated Foley lacking variation, dry acoustic voids on dramatic scenes, and un-ducked dialogue masking.
  - `soniforge qa` renders a crisp `1600x1000` 4-panel dark-studio **`audio_qa_sheet.png`** (Stereo Waveform + Log Spectrogram + Short-Term LUFS Timeline + Stereo Phase Correlation & 6-Band Spectrum) + `qa_report.json` so AI agents can visually verify mix quality before delivery!
- **Native CineForge Integration (`sync-cineforge`)**: Automatically spots frame-accurate footsteps from `pose_map.json` (`feet_contact` rising edges + velocity gait scaling + screen-X stereo panning), `HingedPlane` door swings/slams, and character dialogue — and plugs directly into `cineforge` v8.1+ (`pip install cineforge[audio]`).

---

## Installation

```bash
# Requires Python >= 3.10 and FFmpeg on PATH
pip install -e .

# With developer tools (pytest + ruff)
pip install -e ".[dev]"
```

---

## Quick Start CLI

```bash
# 1. Discover all 64 SFX presets, 12 soundscapes, 10 rooms, 8 voice FX & mastering presets
soniforge presets

# 2. Synthesize a physical SFX preset with 4 round-robin variations + visual Audio QA sheet
soniforge sfx door_wood_slam --out out/door_slam.wav --variations 4 --room wooden_hall --qa

# 3. Synthesize a bespoke multi-layer YAML SFX recipe
soniforge validate examples/demo_sfx_recipe.yaml --strict
soniforge sfx examples/demo_sfx_recipe.yaml --out out/vault_bolt.wav --validate --qa

# 4. Render a full 5-bus cinematic scene with 24-bit stems, 2-pass -16 LUFS mastering & visual QA
soniforge validate examples/demo_soundscape.yaml --strict
soniforge render examples/demo_soundscape.yaml --out out/scene.wav --stems-dir out/stems --validate --strict --qa

# 5. Auto-spot footsteps, HingedPlane doors & stereo pan from a CineForge shot or pose_map
soniforge sync-cineforge path/to/shot.yaml --out work/audio_manifest.yaml \
  --surface concrete --room alley_slapback --soundscape night_city
```

---

## Python SDK Example

```python
from soniforge import (
    SceneAudioConfig,
    RoomConfig,
    SFXEventSpec,
    SoundscapeSpanSpec,
    MasteringConfig,
    render_scene,
    synthesize_sfx,
    write_wav_pcm24,
)

# 1. Direct physical SFX synthesis (48kHz stereo, round-robin variation)
hit = synthesize_sfx("sword_clash", sr=48000, variation=2, pitch_jitter_st=0.4)
write_wav_pcm24("out/sword_clash.wav", hit, sr=48000)

# 2. Full 5-bus scene render with room acoustics, mastering & Visual QA
scene = SceneAudioConfig(
    duration=3.5,
    soundscape_spans=[SoundscapeSpanSpec(kind="rain_storm", start=0.0, end=3.5, gain_db=-15.0)],
    room=RoomConfig(preset="alley_slapback", wet_mix=0.28),
    foley=[
        SFXEventSpec(at=0.25, sfx="footstep_water", pan=-0.4, variation=0, pitch_jitter_st=0.45),
        SFXEventSpec(at=0.65, sfx="footstep_water", pan=0.0, variation=1, pitch_jitter_st=0.45),
        SFXEventSpec(at=1.05, sfx="footstep_water", pan=0.4, variation=2, pitch_jitter_st=0.45),
    ],
    sfx=[SFXEventSpec(at=1.55, sfx="sword_unsheathe", pan=0.15, gain_db=-1.5)],
    cinema_fx=[SFXEventSpec(at=1.80, sfx="sub_boom", gain_db=-3.5)],
    mastering=MasteringConfig(preset="cinema_stream", loudnorm_mode="two_pass"),
)
res = render_scene(scene, out_path="out/alley_scene.wav", stems_dir="out/stems", qa_dir="out/qa")
print(res.qa_report.status, res.qa_report.qa_sheet_path)
```

---

## Strict AI Agent Skills

SoniForge ships with strict, zero-slacking agent rules and reference playbooks ready for autonomous AI sound design:
- [`AGENTS.md`](AGENTS.md) & [`GEMINI.md`](GEMINI.md)
- [`skills/soniforge/SKILL.md`](skills/soniforge/SKILL.md)
- [`skills/soniforge/references/sfx_synthesis_recipes.md`](skills/soniforge/references/sfx_synthesis_recipes.md)
- [`skills/soniforge/references/spatial_mixing_and_voice.md`](skills/soniforge/references/spatial_mixing_and_voice.md)
- [`skills/soniforge/references/cineforge_audio_sync.md`](skills/soniforge/references/cineforge_audio_sync.md)

---

## نبذة سريعة بالعربية

**SoniForge v1.0** هو محرك صوت سينمائي وتوليد مؤثرات صوتية (**SFX & Foley**) مفتوح المصدر **بدون واجهة (Headless)** ومصمّم خصيصاً ليقوده وكلاء الذكاء الاصطناعي عبر أوامر CLI وملفات YAML/JSON ومكتبة بايثون — يعمل مستقلاً بالكامل أو بالربط المباشر مع شقيقه [**CineForge**](https://github.com/AhhmedLM/cineforge).

أبرز ميزات المحرك والمهارة الصارمة:
- **نواة توليد فيزيائي وDSP حتمية 100% أوفلاين (`64` وصفة SFX مدمجة + مؤلّف وصفات YAML متعدد الطبقات)**: خطوات أقدام فيزيائية على 7 أسطح مختلفة، أبواب وميكانيكا، قتال وأسلحة وانفجارات، طبيعة وطقس، مؤثرات سينمائية (`sub_boom`, `cinematic_braam`, `tension_riser`, `whoosh`, `drones`)، وخيال علمي وواجهة — مع مؤلّف وصفات `Transient + Body + Tail` في YAML بدون أي نماذج ثقيلة أو مفاتيح API إجبارية (مع دعم اختياري لملفات WAV ومزوّدي الذكاء الاصطناعي مثل ElevenLabs/AudioGen).
- **12 بيئة صوتية متعددة الطبقات + 10 غرف Convolution Reverb + مكانية 3D + 8 فلاتر حوار**: مطابقة صوتية كاملة للمكان (صدى الأزقة والكاتدرائيات والصحارى والغرف)، توزيع ستيريو ثلاثي الأبعاد مع مسافة ودوبلر، وفلاتر حوار احترافية (`voice_clean`, `voice_cinematic_warm`, `voice_radio`, `voice_helmet`, إلخ).
- **خلاط 5 قنوات (Stems) وماسترنج بمرورين خطيين**: `Sidechain Ducking` تلقائي لحماية وضوح الحوار، ضاغط Soft-Knee ومحدد True Peak، وماسترنج `-16 / -14 / -23 / -24 LUFS` وتصدير `WAV 16/24-bit` و`FLAC/AAC/MP3`.
- **توافق وربط أصيل مع CineForge (`sync-cineforge` / `cineforge audio-spot`)**: قراءة تلقائية لملفات `pose_map.json` و`shot.yaml` لاستخراج لحظات تلامس الأقدام بدقة الإطار وحركة الأبواب (`HingedPlane`) والـ Stereo Pan تلقائياً!
- **مهارات صارمة ضد التخاذل وفحص جودة بصري (`validate --strict` + `audio_qa_sheet.png`)**: يرفض الصافرات والنغمات الأحادية، يرفض "تأثير الرشاش" (تكرار الخطوات بلا تنويع Round-Robin)، يرفض المشاهد الجافة بدون غرفة أو بيئة، ويولّد لوحة فحص بصرية داكنة من 4 رسوم بيانية (`Waveform + Spectrogram + LUFS + Phase Correlation`) ليراجعها وكيل الذكاء الاصطناعي بعينه قبل التسليم.

---

## License

Released under the [MIT License](LICENSE).
