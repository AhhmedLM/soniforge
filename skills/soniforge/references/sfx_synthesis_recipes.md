# SoniForge Reference: Physical SFX Synthesis & YAML Recipe Composer

## 1. The 3-Layer Sound Design Law (Transient + Body + Tail)

Every convincing real-world or cinematic sound effect is built from **3 physical time-frequency phases**:

| Layer Role | Time Window | Frequency Focus | Physical Generators to Use |
|---|---|---|---|
| `transient` | `0–45 ms` | `1.2 kHz – 12 kHz` | `noise_band` (fast `tau_ms: 6..18`), crisp `modal` (`steel`/`glass`/`concrete`) |
| `body` | `5–450 ms` | `120 Hz – 3.5 kHz` | `modal` (material resonance), `karplus` (wood/strings/friction), `fm_metal`, `pitch_drop` |
| `sub` | `0–350 ms` | `28 Hz – 120 Hz` | `pitch_drop` (`start_hz: 120..180, end_hz: 28..45`), `sub_sweep` |
| `tail` / `texture` | `30–2500 ms` | Full-band / scatter | `granular` (gravel, glass shards, sparks, embers), `noise_band` (roar, wind wash) |

> **NEVER** author a custom recipe with only 1 layer or a raw single-oscillator generator (`sine`, `square`, `saw`). `soniforge validate --strict` rejects it automatically.

---

## 2. Complete 64 Built-In Physical SFX Presets by Family

Discover live anytime via `soniforge presets --category sfx`:

- **Foley & Footsteps (13)**:
  `footstep_concrete`, `footstep_gravel`, `footstep_wood`, `footstep_metal`, `footstep_sand`, `footstep_water`, `footstep_snow`, `cloth_rustle`, `cloth_whoosh`, `leather_creak`, `heartbeat`, `breath_gasp`, `body_land_heavy`
  - Key `params`: `gait` (`sneak | walk | jog | run | sprint`), `intensity` (`0.2..1.5`), `size` (`0.5..1.8`), `brightness` (`0.1..1.0`).
- **Doors, Architecture & Mechanics (10)**:
  `door_wood_creak`, `door_wood_slam`, `door_metal_clang`, `door_metal_slide`, `door_latch_click`, `stone_grind`, `stone_slab_impact`, `chain_rattle`, `lever_pull`, `gear_clockwork`
- **Combat, Weapons & Destruction (14)**:
  `punch_body`, `punch_heavy`, `slap_sharp`, `sword_unsheathe`, `sword_clash`, `sword_whoosh`, `arrow_release`, `arrow_impact`, `shield_block`, `glass_shatter`, `wood_splinter`, `body_fall`, `explosion_cinematic`, `gunshot_cinematic`
- **Nature, Weather & Elements (9)**:
  `thunder_crack`, `thunder_rumble`, `fire_crackle`, `water_splash`, `water_drip`, `wind_gust`, `rock_tumble`, `leaves_rustle`, `ice_crack`
- **Cinematic Transitions & Tension (10)**:
  `sub_boom`, `cinematic_braam`, `tension_riser`, `reverse_suck`, `whoosh_fast`, `whoosh_heavy`, `stinger_dark`, `drone_ominous`, `drone_ethereal`, `impact_trailer`
- **Sci-Fi, Magic & UI (8)**:
  `laser_blast`, `energy_charge`, `portal_hum`, `sci_fi_door`, `ui_confirm`, `ui_alert`, `magic_shimmer`, `electric_arc`

---

## 3. Bespoke Custom YAML Recipe Templates

### Template A: Heavy Ancient Vault Lock Slam
```yaml
name: ancient_vault_slam
sample_rate: 48000
channels: 2
room_preset: stone_cathedral
room_mix: 0.28
variations: 3
pitch_jitter_st: 0.4
timbre_jitter: 0.08
layers:
  - role: transient
    generator: noise_band
    delay_ms: 0.0
    duration_s: 0.06
    gain_db: -1.5
    params: {color: white, low_hz: 1400, high_hz: 8200}
    envelope: {attack_ms: 0.4, tau_ms: 14.0}
  - role: body
    generator: modal
    delay_ms: 3.0
    duration_s: 0.65
    gain_db: 0.0
    params: {base_hz: 185, material: steel, decay_s: 0.28, brightness: 0.78}
    saturation: 0.35
  - role: sub
    generator: pitch_drop
    delay_ms: 0.0
    duration_s: 0.55
    gain_db: -0.5
    params: {start_hz: 130, end_hz: 30, sweep_ms: 48, decay_ms: 210, drive: 1.8}
  - role: tail
    generator: granular
    delay_ms: 25.0
    duration_s: 0.55
    gain_db: -6.5
    params: {grain_count: 28, grain_min_ms: 6, grain_max_ms: 22, low_hz: 600, high_hz: 4800, material: stone}
```

### Template B: Cursed Blade Energy Impact (Inline Inside `scene_audio.yaml`)
```yaml
sfx:
  - at: 1.60
    pan: 0.15
    distance_m: 1.8
    gain_db: -1.0
    layers:
      - role: transient
        generator: fm_metal
        delay_ms: 0.0
        duration_s: 0.45
        params: {carrier_hz: 980, mod_ratio: 2.73, mod_index_start: 7.0, decay_s: 0.22}
      - role: sub
        generator: sub_sweep
        delay_ms: 0.0
        duration_s: 0.80
        gain_db: -2.0
        params: {start_hz: 110, end_hz: 32, curve: 1.8, drive: 1.6}
      - role: texture
        generator: granular
        delay_ms: 18.0
        duration_s: 0.75
        gain_db: -5.0
        params: {grain_count: 42, low_hz: 2400, high_hz: 9800, material: glass}
```
