"""Pure OpenCV + NumPy visual dashboard renderer for Week 1 audio & spectral analysis."""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from spectral import AudioSummary


def _make_panel_frame(width: int, height: int, title: str) -> Tuple[np.ndarray, int]:
    """Create a white panel canvas with a crisp dark title header."""
    header_h = 34
    canvas = np.full((height + header_h, width, 3), 252, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (width, header_h), (30, 36, 46), cv2.FILLED)
    cv2.putText(
        canvas,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(canvas, (0, 0), (width - 1, height + header_h - 1), (195, 202, 212), 1)
    return canvas, header_h


def _render_waveform_panel(
    signal: np.ndarray,
    sr: int,
    trim_bounds: Optional[Tuple[int, int]],
    panel_size: Tuple[int, int],
) -> np.ndarray:
    pw, ph = panel_size
    panel, hh = _make_panel_frame(pw, ph, "1. Time-Domain Waveform & Active Speech Region")
    body = panel[hh:, :]

    left, right, top, bottom = 58, pw - 20, 22, ph - 34
    plot_w = right - left
    plot_h = bottom - top
    mid_y = top + plot_h // 2

    # Grid lines
    cv2.rectangle(body, (left, top), (right, bottom), (215, 220, 228), 1)
    for frac, label in [(0.0, "+1.0"), (0.5, " 0.0"), (1.0, "-1.0")]:
        y = int(round(top + frac * plot_h))
        cv2.line(body, (left, y), (right, y), (235, 238, 244), 1)
        cv2.putText(body, label, (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 88, 100), 1, cv2.LINE_AA)

    # Highlight silence-trimmed active region if provided
    n = len(signal)
    if trim_bounds is not None and n > 0:
        s_idx, e_idx = trim_bounds
        sx = left + int(round((s_idx / float(n)) * plot_w))
        ex = left + int(round((e_idx / float(n)) * plot_w))
        cv2.rectangle(body, (sx, top + 1), (ex, bottom - 1), (236, 247, 240), cv2.FILLED)
        cv2.line(body, (sx, top), (sx, bottom), (46, 160, 95), 1)
        cv2.line(body, (ex, top), (ex, bottom), (46, 160, 95), 1)

    # Min/max envelope per horizontal pixel column (crisp waveform rendering)
    if n > 0:
        edges = np.linspace(0, n, plot_w + 1, dtype=np.int64)
        for px in range(plot_w):
            a, b = int(edges[px]), max(int(edges[px]) + 1, int(edges[px + 1]))
            seg = signal[a:min(n, b)]
            if len(seg) == 0:
                continue
            y_hi = mid_y - int(round(float(np.max(seg)) * (plot_h * 0.46)))
            y_lo = mid_y - int(round(float(np.min(seg)) * (plot_h * 0.46)))
            cv2.line(body, (left + px, y_hi), (left + px, y_lo), (195, 110, 35), 1)

    # Time axis ticks
    dur = n / float(sr) if sr > 0 else 0.0
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = int(round(left + frac * plot_w))
        cv2.line(body, (x, bottom), (x, bottom + 4), (120, 128, 140), 1)
        cv2.putText(
            body, f"{frac * dur:.2f}s", (max(left - 8, x - 16), bottom + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA
        )

    return panel


def _render_fft_panel(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    top_peaks_hz: List[float],
    panel_size: Tuple[int, int],
    max_freq_hz: float = 4000.0,
) -> np.ndarray:
    pw, ph = panel_size
    panel, hh = _make_panel_frame(pw, ph, f"2. FFT Magnitude Spectrum (0 - {int(max_freq_hz)} Hz)")
    body = panel[hh:, :]

    left, right, top, bottom = 58, pw - 20, 22, ph - 34
    plot_w = right - left
    plot_h = bottom - top

    cv2.rectangle(body, (left, top), (right, bottom), (215, 220, 228), 1)

    mask = freqs <= max_freq_hz
    f_sub = freqs[mask]
    db_sub = mag_db[mask]
    if len(db_sub) > 0:
        db_max = float(np.max(db_sub))
        db_rel = np.clip(db_sub - db_max, -80.0, 0.0)

        # Horizontal dB grid
        for db_val in (0, -20, -40, -60, -80):
            y = int(round(top + (-db_val / 80.0) * plot_h))
            cv2.line(body, (left, y), (right, y), (235, 238, 244), 1)
            cv2.putText(body, f"{db_val:3d}dB", (6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA)

        # Downsample into plot_w vertical columns (max-hold preserves narrow spectral peaks!)
        xs = np.linspace(0, max_freq_hz, plot_w)
        bin_idx = np.clip(np.searchsorted(f_sub, xs), 0, len(db_rel) - 1)
        pts = []
        for px in range(plot_w):
            i0 = bin_idx[px]
            i1 = bin_idx[min(plot_w - 1, px + 1)]
            val = float(np.max(db_rel[i0 : max(i0 + 1, i1)]))
            y = int(round(top + (-val / 80.0) * plot_h))
            pts.append((left + px, y))

        poly = np.array([(left, bottom)] + pts + [(right - 1, bottom)], dtype=np.int32)
        cv2.fillPoly(body, [poly], (242, 232, 222))
        cv2.polylines(body, [np.array(pts, dtype=np.int32)], False, (185, 85, 35), 2, cv2.LINE_AA)

        # Annotate top peaks within display range without overlapping text labels
        placed_labels: List[Tuple[int, int]] = []
        for peak_hz in top_peaks_hz[:3]:
            if peak_hz > max_freq_hz:
                continue
            px = left + int(round((peak_hz / max_freq_hz) * plot_w))
            nearest = int(np.argmin(np.abs(f_sub - peak_hz)))
            py = int(round(top + (-float(db_rel[nearest]) / 80.0) * plot_h))
            cv2.circle(body, (px, py), 4, (30, 45, 215), -1, cv2.LINE_AA)
            label = f"{peak_hz:.0f}Hz"
            lx = min(right - 52, max(left + 4, px + 6))
            ly = max(top + 14, py + 4)
            while any(abs(lx - ox) < 56 and abs(ly - oy) < 16 for ox, oy in placed_labels):
                ly += 16
            placed_labels.append((lx, ly))
            cv2.putText(body, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 45, 215), 1, cv2.LINE_AA)

    for hz in (0, 1000, 2000, 3000, 4000):
        x = int(round(left + (hz / max_freq_hz) * plot_w))
        cv2.line(body, (x, bottom), (x, bottom + 4), (120, 128, 140), 1)
        tx = min(right - 40, max(left - 6, x - 16))
        cv2.putText(body, f"{hz}Hz", (tx, bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 88, 100), 1, cv2.LINE_AA)

    return panel


def _render_heatmap_panel(
    matrix_db: np.ndarray,
    times: np.ndarray,
    y_ticks: List[Tuple[float, str]],
    title: str,
    panel_size: Tuple[int, int],
) -> np.ndarray:
    pw, ph = panel_size
    panel, hh = _make_panel_frame(pw, ph, title)
    body = panel[hh:, :]

    left, right, top, bottom = 58, pw - 56, 20, ph - 34
    plot_w = right - left
    plot_h = bottom - top

    # Flip vertically so low frequencies sit at the bottom and high frequencies at the top
    clipped = np.clip(matrix_db, -80.0, 0.0)
    norm = ((clipped + 80.0) / 80.0 * 255.0).astype(np.uint8)
    flipped = np.flipud(norm)
    cmap = getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(flipped, cmap)
    resized = cv2.resize(colored, (plot_w, plot_h), interpolation=cv2.INTER_LINEAR)
    body[top:bottom, left:right] = resized
    cv2.rectangle(body, (left, top), (right, bottom), (180, 188, 198), 1)

    # Y-axis frequency ticks (frac: 0 = bottom, 1 = top)
    for frac, label in y_ticks:
        y = int(round(bottom - frac * plot_h))
        cv2.line(body, (left - 4, y), (left, y), (100, 108, 120), 1)
        cv2.putText(body, label, (6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 82, 95), 1, cv2.LINE_AA)

    # X-axis time ticks
    dur = float(times[-1]) if len(times) > 0 else 0.0
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = int(round(left + frac * plot_w))
        cv2.line(body, (x, bottom), (x, bottom + 4), (100, 108, 120), 1)
        cv2.putText(
            body, f"{frac * dur:.2f}s", (max(left - 8, x - 16), bottom + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 82, 95), 1, cv2.LINE_AA
        )

    # Mini dB colorbar on right edge
    cb_left, cb_right = right + 10, right + 22
    grad = np.linspace(255, 0, plot_h, dtype=np.uint8)[:, None]
    cb_img = cv2.applyColorMap(np.repeat(grad, cb_right - cb_left, axis=1), cmap)
    body[top:bottom, cb_left:cb_right] = cb_img
    cv2.rectangle(body, (cb_left, top), (cb_right, bottom), (180, 188, 198), 1)
    cv2.putText(body, "0dB", (cb_right + 4, top + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (75, 82, 95), 1, cv2.LINE_AA)
    cv2.putText(body, "-80", (cb_right + 4, bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (75, 82, 95), 1, cv2.LINE_AA)

    return panel


def save_audio_analysis_dashboard(
    output_path: str,
    clip_name: str,
    signal: np.ndarray,
    sr: int,
    trim_bounds: Optional[Tuple[int, int]],
    fft_freqs: np.ndarray,
    fft_db: np.ndarray,
    top_peaks_hz: List[float],
    stft_times: np.ndarray,
    stft_freqs: np.ndarray,
    stft_mag: np.ndarray,
    mel_times: np.ndarray,
    log_mel_db: np.ndarray,
    summary: AudioSummary,
    panel_size: Tuple[int, int] = (660, 320),
) -> Path:
    """Build and save a 2x2 Week 1 audio spectral analysis dashboard PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Convert STFT magnitude (capped at 8 kHz for speech readability) to relative dB
    f_cap = min(8000.0, sr / 2.0)
    f_mask = stft_freqs <= f_cap
    stft_sub = stft_mag[f_mask]
    stft_ref = max(float(np.max(stft_sub)), 1e-10)
    stft_db = np.maximum(20.0 * np.log10(np.maximum(stft_sub, 1e-10) / stft_ref), -80.0)

    p1 = _render_waveform_panel(signal, sr, trim_bounds, panel_size)
    p2 = _render_fft_panel(fft_freqs, fft_db, top_peaks_hz, panel_size, max_freq_hz=4000.0)
    p3 = _render_heatmap_panel(
        stft_db,
        stft_times,
        y_ticks=[(0.0, "0kHz"), (0.25, "2kHz"), (0.5, "4kHz"), (0.75, "6kHz"), (1.0, "8kHz")],
        title="3. STFT Spectrogram (Linear Frequency, 0 - 8 kHz)",
        panel_size=panel_size,
    )
    p4 = _render_heatmap_panel(
        log_mel_db,
        mel_times,
        y_ticks=[(0.0, "40Hz"), (0.33, "500Hz"), (0.67, "2kHz"), (1.0, "8kHz")],
        title=f"4. Log-Mel Spectrogram ({log_mel_db.shape[0]} Mel Bands)",
        panel_size=panel_size,
    )

    pad = 14
    banner_h = 46
    ph, pw = p1.shape[:2]
    grid_h = banner_h + 2 * ph + 3 * pad
    grid_w = 2 * pw + 3 * pad
    canvas = np.full((grid_h, grid_w, 3), 232, dtype=np.uint8)

    # Top metadata banner
    cv2.rectangle(canvas, (0, 0), (grid_w, banner_h), (20, 26, 34), cv2.FILLED)
    banner_txt = (
        f"Voice-Cloning_TL Week 1  |  {clip_name}  |  "
        f"{summary.sample_rate} Hz  |  {summary.duration_sec:.2f} s  |  "
        f"Centroid: {summary.spectral_centroid_hz:.0f} Hz  |  "
        f"Est. F0: {summary.estimated_pitch_hz:.0f} Hz"
    )
    cv2.putText(canvas, banner_txt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 1, cv2.LINE_AA)

    panels = [[p1, p2], [p3, p4]]
    for r in range(2):
        for c in range(2):
            y = banner_h + pad + r * (ph + pad)
            x = pad + c * (pw + pad)
            canvas[y : y + ph, x : x + pw] = panels[r][c]

    cv2.imwrite(str(out), canvas)
    return out
