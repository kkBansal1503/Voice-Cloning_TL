"""Week 4: Automated 720p multi-scene Voice-Cloning_TL showcase demo video & keyframe preview."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import List, Tuple
import cv2
import numpy as np

from audio_io import load_wav, save_wav
from visualize import _make_panel_frame


def _compose_slide(
    image: np.ndarray,
    title: str,
    subtitle: str,
    size: Tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Letterbox any BGR dashboard cleanly into a 1280x720 dark-header presentation frame."""
    w, h = size
    header_h = 68
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (w, header_h), (18, 22, 28), cv2.FILLED)
    cv2.line(canvas, (0, header_h), (w, header_h), (65, 195, 115), 2)
    cv2.putText(canvas, title, (24, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 188, 204), 1, cv2.LINE_AA)

    avail_h = h - header_h - 24
    avail_w = w - 32
    ih, iw = image.shape[:2]
    scale = min(avail_w / float(iw), avail_h / float(ih))
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)

    y0 = header_h + 12 + (avail_h - nh) // 2
    x0 = 16 + (avail_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _draw_progress_bar(frame: np.ndarray, progress: float) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    bar_w = int(np.clip(progress, 0.0, 1.0) * w)
    cv2.rectangle(out, (0, h - 6), (w, h), (40, 46, 56), cv2.FILLED)
    if bar_w > 0:
        cv2.rectangle(out, (0, h - 6), (bar_w, h), (65, 195, 115), cv2.FILLED)
    return out


def _crossfade(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0)


def _build_soundtrack(repo_root: Path, target_sec: float, sr: int = 22050) -> np.ndarray:
    """Assemble a clean stitched audio soundtrack from existing Week 1-3 WAV clips."""
    candidates = [
        repo_root / "data" / "sample_speech.wav",
        repo_root / "outputs" / "week2" / "cloned_speaker_low.wav",
        repo_root / "outputs" / "week3" / "enhanced_speaker_noisy.wav",
        repo_root / "outputs" / "week2" / "cloned_speaker_high.wav",
    ]
    target_samples = int(round(target_sec * sr))
    pieces: List[np.ndarray] = []
    gap = np.zeros(int(0.25 * sr), dtype=np.float32)

    for wav in candidates:
        if wav.exists():
            sig, _ = load_wav(str(wav), target_sr=sr)
            # Take up to 2.4s from each clip for clean scene alignment
            pieces.append(sig[: int(2.4 * sr)])
            pieces.append(gap)

    if not pieces:
        return np.zeros(target_samples, dtype=np.float32)

    stitched = np.concatenate(pieces)
    if len(stitched) < target_samples:
        stitched = np.pad(stitched, (0, target_samples - len(stitched)))
    return stitched[:target_samples].astype(np.float32)


def record_voice_demo(
    repo_root: str = ".",
    output_dir: str = "outputs/week4",
    fps: int = 24,
) -> Tuple[Path, Path, int]:
    """
    Record a 4-scene 720p showcase demo video (`outputs/week4/demo_video.mp4`) covering
    Weeks 1-4 (with muxed audio track when `ffmpeg` is available) plus a 2x2 preview PNG.
    """
    root = Path(repo_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "demo_video.mp4"
    preview_path = out_dir / "week4_demo_preview.png"

    scene_specs = [
        (
            root / "outputs" / "week1_speech_analysis.png",
            "Scene 1 (Week 1): Audio Fundamentals — Waveform, FFT, STFT & 80-Band Log-Mel",
            "WAV preprocessing, silence trimming, pitch F0 estimation, and spectral diagnostics",
            "Scene 1 (0:01) — Week 1 Spectral Analysis",
        ),
        (
            root / "outputs" / "week2" / "week2_cloning_comparison.png",
            "Scene 2 (Week 2): End-to-End Voice Cloning MVP (XTTS-v2 + Local Formant Transfer)",
            "Low (121 Hz, Sim=0.988) vs High (242 Hz, Sim=0.975) voice transfer with <0.5 Hz pitch error",
            "Scene 2 (0:04) — Week 2 Voice Cloning MVP",
        ),
        (
            root / "outputs" / "week3" / "week3_denoising_enhancement.png",
            "Scene 3 (Week 3): STFT Spectral Denoising (+8.1 dB SNR) & Multi-Speaker Studio",
            "High-pass hum removal, overlap-add denoising, loudness limiting, and Streamlit UI",
            "Scene 3 (0:06) — Week 3 Denoising (+8.1 dB)",
        ),
        (
            root / "outputs" / "week4" / "week4_cross_voice_evaluation.png",
            "Scene 4 (Week 4): Cross-Voice & Multi-Input Evaluation Scorecard (8/8 PASS)",
            "Verified across 4 voices + 4 text edge cases, packaged with CLI & 1-click Colab notebook",
            "Scene 4 (0:09) — Week 4 Final Scorecard (8/8)",
        ),
    ]

    slides: List[Tuple[str, np.ndarray]] = []
    for img_path, title, subtitle, kf_label in scene_specs:
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Required visual dashboard not found: {img_path}")
        slides.append((kf_label, _compose_slide(img, title, subtitle)))

    per_scene = int(2.4 * fps)
    fade_frames = max(4, int(0.35 * fps))
    size = (1280, 720)
    all_frames: List[np.ndarray] = []

    for idx, (_, slide) in enumerate(slides):
        for _ in range(per_scene):
            all_frames.append(slide)
        if idx + 1 < len(slides):
            nxt = slides[idx + 1][1]
            for f in range(1, fade_frames + 1):
                all_frames.append(_crossfade(slide, nxt, f / float(fade_frames + 1)))

    total_frames = len(all_frames)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_mp4 = tmp / "silent_demo.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(fps), size)
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {raw_mp4}")
        try:
            for i, fr in enumerate(all_frames):
                writer.write(_draw_progress_bar(fr, (i + 1) / float(total_frames)))
        finally:
            writer.release()

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            track_wav = tmp / "soundtrack.wav"
            save_wav(str(track_wav), _build_soundtrack(root, total_frames / float(fps), sr=22050), sr=22050)
            res = subprocess.run(
                [
                    ffmpeg_bin, "-y",
                    "-i", str(raw_mp4),
                    "-i", str(track_wav),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                    "-c:a", "aac", "-b:a", "128k",
                    "-shortest",
                    str(video_path),
                    "-loglevel", "error",
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0 or not video_path.exists():
                shutil.copy2(raw_mp4, video_path)
        else:
            shutil.copy2(raw_mp4, video_path)

    # Build crisp 2x2 keyframe preview PNG for inline README / PR display
    pad = 14
    pw, ph = 580, 326
    panels = []
    for kf_label, slide in slides:
        p, hh = _make_panel_frame(pw, ph, kf_label)
        p[hh:, :] = cv2.resize(slide, (pw, ph), interpolation=cv2.INTER_AREA)
        panels.append(p)

    ph_f, pw_f = panels[0].shape[:2]
    grid = np.full((2 * ph_f + 3 * pad, 2 * pw_f + 3 * pad, 3), 232, dtype=np.uint8)
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, 2)
        y = pad + r * (ph_f + pad)
        x = pad + c * (pw_f + pad)
        grid[y : y + ph_f, x : x + pw_f] = panel
    cv2.imwrite(str(preview_path), grid)

    return video_path, preview_path, total_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 4: Record 720p Voice-Cloning_TL demo video.")
    parser.add_argument("--save-output", type=str, default="outputs/week4", help="Output directory.")
    parser.add_argument("--fps", type=int, default=24, help="Video frame rate (default: 24).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path, preview_path, n_frames = record_voice_demo(output_dir=args.save_output, fps=args.fps)
    print(f"Recorded demo video: {video_path} ({n_frames} frames @ {args.fps} FPS = {n_frames / args.fps:.1f}s)")
    print(f"Saved preview PNG  : {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
