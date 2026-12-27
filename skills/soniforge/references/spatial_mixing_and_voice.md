# SoniForge Reference: Spatial Acoustics, Voice FX, Mastering & Surgical Mix Repair

## 1. Location-to-Room & Soundscape Pairing Matrix

Never leave characters floating in dry silence. Match the visual environment to BOTH a multi-layer `soundscape` and a physical `room` impulse response:

| Visual Setting | Recommended `soundscape` | Recommended `room.preset` | Typical `room.wet_mix` |
|---|---|---|---|
| Desert exterior / sand dunes | `desert_wind` or `high_wind` | `open_desert` | `0.16 – 0.24` |
| Urban night street / rain chase | `night_city` or `rain_storm` | `alley_slapback` | `0.24 – 0.34` |
| Cyberpunk neon alley | `cyberpunk_alley` | `alley_slapback` | `0.25 – 0.35` |
| Tavern / cabin / hearth interior | `hearth_interior` | `wooden_hall` | `0.22 – 0.32` |
| Quiet apartment / office | `room_tone_quiet` | `small_room` | `0.18 – 0.26` |
| Cathedral / dungeon / cave | `dungeon_cavern` | `stone_cathedral` | `0.34 – 0.48` |
| Canyon / cliffside / mountain | `high_wind` | `canyon_echo` | `0.28 – 0.42` |
| Spaceship / bunker / corridor | `spaceship_bridge` | `metal_corridor` | `0.24 – 0.36` |
| Forest / park daytime | `forest_day` | `open_desert` | `0.14 – 0.20` |
| Ocean beach / harbor | `ocean_shore` | `open_desert` | `0.18 – 0.24` |
| Underwater sequence | `ocean_shore` (`brightness: 0.1`) | `underwater` | `0.45 – 0.65` |
| Inside spacesuit / visor POV | `spaceship_bridge` | `helmet_interior` | `0.30 – 0.40` |

---

## 2. 3D Panning, Distance & Bus Gain Staging Laws

- **Screen-to-Pan Rule**: Map visual character X position across the screen gently into `pan: [-0.75, +0.75]`. Keep lead dialogue close to center (`pan: [-0.25, +0.25]`).
- **Distance Rule (`distance_m`)**:
  - Close-up / foreground action: `0.9 – 1.8 m` (crisp high frequencies, lower reverb ratio).
  - Midground walking/talking: `2.0 – 4.0 m` (natural HF air rolloff).
  - Distant thunder/explosions/traffic: `6.0 – 18.0 m` (warm air absorption + heavier reverb blend).
- **Moving Sources**: Animate `keyframes.pan` and `keyframes.distance_m` or set `doppler_mps` (`+15` approaching, `-15` receding) for flybys, arrows, and fast vehicles.
- **5-Bus Headroom Hierarchy**:
  1. `dialogue`: `0.0 dB` (anchor of intelligibility — drives sidechain ducking)
  2. `foley`: `-2.5` to `-1.0 dB` (grounded physical realism)
  3. `sfx`: `-1.5` to `0.0 dB` (impacts, weapons, doors)
  4. `cinema_fx`: `-4.0` to `-1.5 dB` (risers, sub-booms, drones — auto-ducked `-3.5..-5.0 dB` under dialogue)
  5. `ambience`: `-16.0` to `-12.0 dB` (continuous world bed — auto-ducked `-5.5..-7.5 dB` under dialogue)

---

## 3. Dialogue & Voice FX Chains (8 Presets)

- `voice_clean`: Clean broadcast HPF (80Hz), low-mid boxiness cut, 3.1kHz clarity boost, soft de-esser.
- `voice_cinematic_warm`: Theatrical warm chest boost + smooth air shelf + subtle analog saturation.
- `voice_radio`: Bandpass 380–3200Hz + saturation + authentic radio static hiss.
- `voice_phone`: Tight telecom bandwidth filter + compression.
- `voice_megaphone`: Aggressive horn resonance + slapback alley tail.
- `voice_helmet`: Enclosed visor cavity resonance (`helmet_interior` convolution).
- `voice_intercom`: Metallic corridor speaker + subtle 60Hz hum.
- `voice_ghost`: Pre-verb reversed shimmer + stone cathedral tail.

---

## 4. Broadcast & Cinema Mastering Standards

| Preset | Integrated LUFS | True Peak Ceiling | Best For |
|---|---|---|---|
| `cinema_stream` (Default) | `-16.0 LUFS` | `-1.5 dBTP` | CineForge MP4s, web films, streaming shorts |
| `youtube_web` | `-14.0 LUFS` | `-1.0 dBTP` | YouTube, social clips, trailers |
| `broadcast_ebu` | `-23.0 LUFS` | `-1.0 dBTP` | EBU R128 broadcast / TV deliverables |
| `cinema_theatrical` | `-24.0 LUFS` | `-2.0 dBTP` | High-dynamic-range theatrical cinema |

---

## 5. Surgical Audio Repair Cookbook (Using `audio_qa_sheet.png`)

When inspecting `audio_qa_sheet.png` + `qa_report.json`:

1. **Red Clipping Bars in Panel 1 OR `true_peak_dbtp > -1.0`**:
   - Lower hot event `gain_db` by `-2..-4 dB`, enable `mastering.soft_knee_compressor: {enabled: true, threshold_db: -12.0, ratio: 2.4}`, and keep `loudnorm_mode: two_pass`.
2. **Thin Single Horizontal Line in Panel 2 (Spectrogram)**:
   - Synthetic tone detected! Replace with a built-in physical preset or add `transient` + `granular`/`noise_band` layers.
3. **LUFS Curve Spikes (`max_dynamic_jump_db > 22 dB`) in Panel 3**:
   - Enable `mastering.soft_knee_compressor` (`threshold_db: -12.0, ratio: 2.5`) or soften the abrupt impact `gain_db` by `-3 dB`.
4. **Phase Correlation `< +0.20` (Yellow/Red Bar in Panel 4)**:
   - Reduce `soundscape.stereo_width` to `<= 0.9` and `room.stereo_width` to `<= 0.9`.
5. **Low-Mid Mud (`low_mid_mud_pct > 65%` in Panel 4)**:
   - Lower overlapping `drone_ominous` / `sub_boom` gains by `-3 dB`, verify dialogue uses `voice_clean` or `voice_cinematic_warm` (80Hz HPF + 280Hz cut), and lower `room.wet_mix` slightly.
