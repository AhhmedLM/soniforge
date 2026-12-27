"""Dark-studio visual Audio QA sheet renderer (`audio_qa_sheet.png`) using pure Pillow + NumPy/SciPy (zero matplotlib)."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import stft

from ..core.audio_io import ensure_stereo, load_audio
from ..core.config import dump_manifest
from ..core.types import AudioQAReport
from .metrics import analyze_audio_array, compute_short_term_lufs

# Perceptual Inferno-inspired LUT (256 x 3 uint8) for studio spectrogram contrast
_INFERNO_STOPS = np.array(
    [
        [10, 12, 20],
        [45, 16, 82],
        [118, 28, 108],
        [188, 55, 84],
        [241, 118, 38],
        [252, 205, 68],
        [252, 252, 212],
    ],
    dtype=np.float32,
)


def _inferno_lut() -> np.ndarray:
    xs = np.linspace(0.0, 1.0, len(_INFERNO_STOPS))
    xi = np.linspace(0.0, 1.0, 256)
    lut = np.stack([np.interp(xi, xs, _INFERNO_STOPS[:, c]) for c in range(3)], axis=1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        p = Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_panel_box(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, title: str, font_title: ImageFont.ImageFont) -> None:
    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 24, 34), outline=(52, 62, 82), width=1)
    draw.text((x0 + 14, y0 + 8), title, fill=(196, 212, 236), font=font_title)


def _draw_waveform_panel(
    draw: ImageDraw.ImageDraw,
    st: np.ndarray,
    sr: int,
    box: tuple[int, int, int, int],
    font_sm: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 52, y0 + 34, x1 - 18, y1 - 24
    w = max(16, px1 - px0)
    h = max(16, py1 - py0)
    half_h = h // 2
    n = st.shape[0]
    dur = n / float(max(1, sr))

    # Channel guide lines
    for ch_idx, label, color in ((0, "L", (72, 198, 255)), (1, "R", (104, 232, 168))):
        cy = py0 + ch_idx * half_h + half_h // 2
        amp_h = max(8, int(half_h * 0.43))
        draw.line([(px0, cy), (px1, cy)], fill=(42, 50, 68), width=1)
        draw.text((x0 + 18, cy - 7), label, fill=color, font=font_sm)
        if n > 0:
            ch = st[:, ch_idx]
            edges = np.linspace(0, n, w + 1).astype(int)
            for col in range(w):
                a, b = int(edges[col]), int(edges[col + 1])
                if b <= a:
                    b = min(n, a + 1)
                seg = ch[a:b]
                lo = float(np.min(seg))
                hi = float(np.max(seg))
                ya = int(cy - hi * amp_h)
                yb = int(cy - lo * amp_h)
                is_clip = max(abs(lo), abs(hi)) >= 0.995
                c_draw = (255, 76, 88) if is_clip else color
                draw.line([(px0 + col, ya), (px0 + col, max(ya + 1, yb))], fill=c_draw, width=1)

    # Time ticks
    for i in range(6):
        u = i / 5.0
        tx = int(px0 + u * w)
        draw.line([(tx, py0), (tx, py1)], fill=(34, 40, 56), width=1)
        draw.text((tx - 10, py1 + 4), f"{u * dur:.2f}s", fill=(138, 152, 176), font=font_sm)


def _draw_spectrogram_panel(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    st: np.ndarray,
    sr: int,
    box: tuple[int, int, int, int],
    font_sm: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 56, y0 + 34, x1 - 18, y1 - 24
    w = max(16, px1 - px0)
    h = max(16, py1 - py0)
    mono = st.mean(axis=1)
    if mono.size < 64:
        return

    nperseg = min(1024, max(64, len(mono) // 4))
    noverlap = int(nperseg * 0.75)
    f, _t, zxx = stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag_db = 20.0 * np.log10(np.maximum(np.abs(zxx), 1e-6))

    # Map linear STFT frequency bins onto log frequency axis [40Hz .. min(16000Hz, sr*0.48)]
    f_min = 40.0
    f_max = min(16000.0, sr * 0.48)
    log_freqs = np.geomspace(f_min, f_max, h)
    # Vectorized frequency resampling into h log-spaced rows
    row_idx = np.interp(log_freqs, f, np.arange(len(f), dtype=np.float32))
    r0 = np.clip(np.floor(row_idx).astype(int), 0, len(f) - 1)
    r1 = np.clip(r0 + 1, 0, len(f) - 1)
    frac = (row_idx - r0)[:, None]
    spec_log = (1.0 - frac) * mag_db[r0, :] + frac * mag_db[r1, :]
    # Flip vertically so high frequencies are at top
    spec_log = spec_log[::-1, :]

    # Normalize dB range [-82 dB .. -6 dB] -> [0..255]
    norm = np.clip((spec_log + 82.0) / 76.0, 0.0, 1.0)
    idx_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    lut = _inferno_lut()
    rgb = lut[idx_u8]
    spec_img = Image.fromarray(rgb, mode="RGB").resize((w, h), resample=Image.Resampling.BILINEAR)
    img.paste(spec_img, (px0, py0))
    draw.rectangle([px0, py0, px1, py1], outline=(58, 70, 92), width=1)

    # Frequency labels on left
    for hz in (60, 200, 500, 1000, 3000, 8000, 14000):
        if hz > f_max:
            continue
        u_y = 1.0 - (math.log(hz / f_min) / math.log(f_max / f_min))
        yy = int(py0 + u_y * h)
        draw.line([(px0, yy), (px0 + 5, yy)], fill=(210, 220, 238), width=1)
        lbl = f"{hz // 1000}k" if hz >= 1000 else f"{hz}"
        draw.text((x0 + 12, yy - 6), lbl, fill=(148, 164, 190), font=font_sm)


def _draw_lufs_panel(
    draw: ImageDraw.ImageDraw,
    st: np.ndarray,
    sr: int,
    report: AudioQAReport,
    target_lufs: float | None,
    box: tuple[int, int, int, int],
    font_sm: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 56, y0 + 34, x1 - 18, y1 - 26
    w = max(16, px1 - px0)
    h = max(16, py1 - py0)

    db_min, db_max = -60.0, 0.0
    for db_mark in (-48, -36, -24, -16, -6):
        uy = (db_max - db_mark) / (db_max - db_min)
        yy = int(py0 + uy * h)
        draw.line([(px0, yy), (px1, yy)], fill=(38, 46, 62), width=1)
        draw.text((x0 + 12, yy - 6), f"{db_mark:>3}", fill=(138, 152, 176), font=font_sm)

    if target_lufs is not None:
        uy = np.clip((db_max - float(target_lufs)) / (db_max - db_min), 0.0, 1.0)
        ty = int(py0 + uy * h)
        draw.line([(px0, ty), (px1, ty)], fill=(76, 222, 138), width=2)
        draw.text((px1 - 120, max(py0 + 2, ty - 15)), f"Target {target_lufs:.1f} LUFS", fill=(76, 222, 138), font=font_sm)

    times, vals = compute_short_term_lufs(st, sr=sr)
    dur = max(1e-3, st.shape[0] / float(max(1, sr)))
    pts = []
    for t_v, l_v in zip(times, vals):
        xx = int(px0 + np.clip(t_v / dur, 0.0, 1.0) * w)
        yy = int(py0 + np.clip((db_max - float(l_v)) / (db_max - db_min), 0.0, 1.0) * h)
        pts.append((xx, yy))
    if len(pts) >= 2:
        draw.line(pts, fill=(255, 190, 74), width=2)
    elif len(pts) == 1:
        draw.ellipse([pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3], fill=(255, 190, 74))

    draw.text(
        (px0 + 8, py1 + 5),
        f"Integrated: {report.integrated_lufs:.1f} LUFS  |  True Peak: {report.true_peak_dbtp:.2f} dBTP  |  Max Jump: +{report.max_dynamic_jump_db:.1f} dB",
        fill=(210, 222, 240),
        font=font_sm,
    )


def _draw_phase_and_spectrum_panel(
    draw: ImageDraw.ImageDraw,
    report: AudioQAReport,
    box: tuple[int, int, int, int],
    font_sm: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = x0 + 24, y0 + 38, x1 - 24, y1 - 20

    # 1. Stereo Phase Correlation Bar (-1 .. 0 .. +1)
    bar_y0, bar_y1 = py0 + 6, py0 + 28
    draw.text((px0, bar_y0 - 16), f"Stereo Phase Correlation: {report.phase_correlation:+.2f}", fill=(208, 220, 238), font=font_sm)
    draw.rectangle([px0, bar_y0, px1, bar_y1], fill=(30, 36, 50), outline=(66, 78, 102), width=1)
    mid_x = (px0 + px1) // 2
    draw.line([(mid_x, bar_y0), (mid_x, bar_y1)], fill=(120, 132, 158), width=1)
    corr = float(np.clip(report.phase_correlation, -1.0, 1.0))
    fill_x = int(px0 + ((corr + 1.0) * 0.5) * (px1 - px0))
    c_bar = (76, 222, 138) if corr >= 0.2 else ((255, 196, 68) if corr >= 0.0 else (255, 76, 88))
    draw.rectangle([min(mid_x, fill_x), bar_y0 + 3, max(mid_x, fill_x), bar_y1 - 3], fill=c_bar)
    draw.text((px0, bar_y1 + 3), "-1.0 (Cancel)", fill=(230, 105, 112), font=font_sm)
    draw.text((mid_x - 10, bar_y1 + 3), "0.0", fill=(150, 162, 184), font=font_sm)
    draw.text((px1 - 82, bar_y1 + 3), "+1.0 (Mono)", fill=(120, 222, 164), font=font_sm)

    # 2. 6-Band Spectral Balance Bars
    sb = report.spectral_balance or {}
    bands = [
        ("Sub 20-80", float(sb.get("sub_pct", 0.0)), (108, 154, 255)),
        ("Bass 80-200", float(sb.get("bass_pct", 0.0)), (84, 196, 255)),
        ("Mud 200-500", float(sb.get("low_mid_mud_pct", 0.0)), (255, 168, 72)),
        ("Mid 500-2k", float(sb.get("mid_pct", 0.0)), (112, 228, 168)),
        ("Pres 2k-6k", float(sb.get("presence_pct", 0.0)), (250, 220, 96)),
        ("Air 6k-16k", float(sb.get("air_pct", 0.0)), (214, 146, 255)),
    ]
    sy = bar_y1 + 28
    avail_h = max(60, py1 - sy - 22)
    row_h = max(14, avail_h // len(bands))
    bar_x0 = px0 + 110
    bar_w = max(40, px1 - bar_x0 - 52)
    for idx, (lbl, pct, col) in enumerate(bands):
        ry = sy + idx * row_h
        draw.text((px0, ry + 1), lbl, fill=(182, 198, 222), font=font_sm)
        draw.rectangle([bar_x0, ry + 2, bar_x0 + bar_w, ry + row_h - 4], fill=(30, 36, 50))
        fw = int(bar_w * np.clip(pct / 100.0, 0.0, 1.0))
        if fw > 0:
            draw.rectangle([bar_x0, ry + 2, bar_x0 + fw, ry + row_h - 4], fill=col)
        draw.text((bar_x0 + bar_w + 6, ry + 1), f"{pct:4.1f}%", fill=(210, 222, 240), font=font_sm)


def render_audio_qa_sheet(
    samples: np.ndarray,
    sr: int,
    report: AudioQAReport,
    out_png: str | Path,
    target_lufs: float | None = None,
) -> Path:
    """Render a 1600x1000 4-panel studio Audio QA sheet PNG for AI visual inspection."""
    st = ensure_stereo(samples)
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (13, 16, 23))
    draw = ImageDraw.Draw(img)

    font_hdr = _load_font(22)
    font_title = _load_font(15)
    font_sm = _load_font(12)

    # Header Banner
    status_u = report.status.upper()
    badge_bg = (34, 168, 96) if report.status == "pass" else ((220, 156, 36) if report.status == "warn" else (216, 58, 68))
    draw.rectangle([0, 0, w, 64], fill=(18, 22, 32))
    draw.line([(0, 64), (w, 64)], fill=(54, 64, 86), width=1)
    draw.rounded_rectangle([20, 14, 134, 50], radius=6, fill=badge_bg)
    draw.text((42, 20), status_u, fill=(255, 255, 255), font=font_hdr)

    name = Path(report.audio_path).name if report.audio_path else "audio_mix"
    hdr_info = (
        f"SoniForge Audio QA  |  {name}  |  {report.duration_s:.2f}s  |  "
        f"{report.sample_rate}Hz {report.channels}ch  |  {report.integrated_lufs:.1f} LUFS  |  "
        f"TP {report.true_peak_dbtp:.2f} dBTP  |  Crest {report.crest_db:.1f} dB"
    )
    draw.text((152, 22), hdr_info, fill=(230, 238, 250), font=font_title)

    # 4 Studio Panels
    p1 = (20, 82, 790, 500)
    p2 = (810, 82, 1580, 500)
    p3 = (20, 520, 790, 916)
    p4 = (810, 520, 1580, 916)

    _draw_panel_box(draw, *p1, "1. STEREO WAVEFORM (L / R) & CLIPPING GUARD", font_title)
    _draw_waveform_panel(draw, st, sr, p1, font_sm)

    _draw_panel_box(draw, *p2, "2. LOG-FREQUENCY SPECTROGRAM (40 Hz - 16 kHz)", font_title)
    _draw_spectrogram_panel(img, draw, st, sr, p2, font_sm)

    _draw_panel_box(draw, *p3, "3. SHORT-TERM LOUDNESS (LUFS) & DYNAMIC RANGE TIMELINE", font_title)
    _draw_lufs_panel(draw, st, sr, report, target_lufs, p3, font_sm)

    _draw_panel_box(draw, *p4, "4. STEREO PHASE CORRELATION & 6-BAND SPECTRAL BALANCE", font_title)
    _draw_phase_and_spectrum_panel(draw, report, p4, font_sm)

    # Footer Diagnostics Banner
    draw.rectangle([20, 932, 1580, 986], fill=(20, 24, 34), outline=(52, 62, 82), width=1)
    notes = list(report.errors) + list(report.warnings)
    if notes:
        msg = "  •  ".join(notes[:3])
        col = (255, 118, 124) if report.errors else (255, 206, 98)
    else:
        msg = "ALL BROADCAST & ACOUSTIC QA GATES PASSED — ZERO CLIPPING, HEALTHY PHASE, CLEAN SPECTRUM"
        col = (102, 232, 158)
    draw.text((34, 952), msg[:175], fill=col, font=font_sm)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p))
    return out_p


def inspect_audio(
    audio_path: str | Path,
    out_dir: str | Path,
    target_lufs: float | None = -16.0,
    max_true_peak_dbtp: float = -0.9,
    jump_warn_db: float = 22.0,
) -> AudioQAReport:
    """Inspect any WAV/FLAC/MP3/AAC/MP4 file: compute quantitative QA metrics, render `audio_qa_sheet.png`, and save `qa_report.json`."""
    ap = Path(audio_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    samples, sr = load_audio(ap, target_sr=48000, channels=None)
    sheet_path = out / "audio_qa_sheet.png"
    report = analyze_audio_array(
        samples,
        sr=sr,
        audio_path=str(ap),
        qa_sheet_path=str(sheet_path),
        target_lufs=target_lufs,
        max_true_peak_dbtp=max_true_peak_dbtp,
        jump_warn_db=jump_warn_db,
    )
    render_audio_qa_sheet(samples, sr=sr, report=report, out_png=sheet_path, target_lufs=target_lufs)
    dump_manifest(out / "qa_report.json", asdict(report))
    return report
