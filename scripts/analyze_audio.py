"""Standalone Week 1 DSP Audio Analyzer CLI.

Analyzes a WAV (or Librosa-readable) audio file independently of Streamlit and
Coqui XTTS-v2, prints key signal metrics, and saves waveform, Mel-spectrogram,
and optional FFT magnitude spectrum plots into ``outputs/``.

Example:
    python scripts/analyze_audio.py path/to/audio.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib

# Use a non-interactive backend so the script runs cleanly in headless terminals.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# Ensure repository root is importable when executed directly from VS Code / CLI.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    OUTPUTS_DIR,
)
from src.audio_utils import compute_mel_db  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the DSP analyzer."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyze an audio file and save waveform, Mel-spectrogram, and "
            "optional FFT magnitude spectrum plots to outputs/."
        )
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Path to the input audio file (e.g., WAV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help=f"Directory where plots will be saved (default: {OUTPUTS_DIR}).",
    )
    parser.add_argument(
        "--n-fft",
        type=int,
        default=DEFAULT_N_FFT,
        help=f"FFT window size (default: {DEFAULT_N_FFT}).",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=DEFAULT_HOP_LENGTH,
        help=f"STFT hop length in samples (default: {DEFAULT_HOP_LENGTH}).",
    )
    parser.add_argument(
        "--n-mels",
        type=int,
        default=DEFAULT_N_MELS,
        help=f"Number of Mel filterbank bins (default: {DEFAULT_N_MELS}).",
    )
    parser.add_argument(
        "--no-fft",
        action="store_true",
        help="Skip generating the FFT magnitude spectrum plot.",
    )
    return parser.parse_args(argv)


def _detect_channels(audio_path: Path) -> int:
    """Inspect original channel count without altering the audio file."""
    try:
        info = sf.info(str(audio_path))
        return int(info.channels)
    except Exception:
        data, _ = librosa.load(str(audio_path), sr=None, mono=False)
        if data.ndim == 1:
            return 1
        return int(data.shape[0])


def load_and_summarize(audio_path: Path) -> tuple[np.ndarray, int, dict[str, float | int]]:
    """Validate and load an audio file using Librosa and compute signal metrics."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not audio_path.is_file():
        raise ValueError(f"Input path is not a file: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path}")

    try:
        channels = _detect_channels(audio_path)
        y_mono, sr = librosa.load(str(audio_path), sr=None, mono=True)
    except Exception as exc:
        raise ValueError(f"Failed to read audio file '{audio_path}': {exc}") from exc

    if y_mono.size == 0:
        raise ValueError(f"Audio file contains no samples: {audio_path}")
    if not np.all(np.isfinite(y_mono)):
        raise ValueError(f"Audio file contains non-finite (NaN/Inf) samples: {audio_path}")

    y_mono = np.asarray(y_mono, dtype=np.float32)
    sr_int = int(sr)
    duration = float(y_mono.size) / float(sr_int)
    peak = float(np.max(np.abs(y_mono)))
    rms = float(np.sqrt(np.mean(np.square(y_mono, dtype=np.float64))))

    metrics: dict[str, float | int] = {
        "duration_sec": duration,
        "sample_rate": sr_int,
        "channels": channels,
        "samples": int(y_mono.size),
        "peak_amplitude": peak,
        "rms_amplitude": rms,
    }
    return y_mono, sr_int, metrics


def save_waveform_plot(y: np.ndarray, sr: int, output_path: Path, title_stem: str) -> None:
    """Save a labeled time-domain waveform plot."""
    times = np.arange(y.size, dtype=np.float64) / float(sr)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    try:
        ax.plot(times, y, color="#1f77b4", linewidth=0.7, label="Mono Waveform")
        ax.set_title(f"Waveform — {title_stem}")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (normalized)")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def save_mel_spectrogram_plot(
    y: np.ndarray,
    sr: int,
    output_path: Path,
    title_stem: str,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> None:
    """Save a peak-referenced Mel-spectrogram plot in decibels."""
    mel_db = compute_mel_db(y, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    try:
        img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            ax=ax,
        )
        colorbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
        colorbar.set_label("Power (dB, peak-referenced)")
        ax.set_title(f"Mel-Spectrogram ({n_mels} bands) — {title_stem}")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Frequency (Hz)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def save_fft_spectrum_plot(y: np.ndarray, sr: int, output_path: Path, title_stem: str) -> None:
    """Save a single-sided FFT magnitude spectrum plot."""
    window = np.hanning(y.size)
    spectrum = np.abs(np.fft.rfft(y * window))
    freqs = np.fft.rfftfreq(y.size, d=1.0 / float(sr))

    # Avoid log(0) while preserving relative magnitude differences.
    mag_db = 20.0 * np.log10(np.maximum(spectrum / max(float(np.max(spectrum)), 1e-12), 1e-6))

    fig, ax = plt.subplots(figsize=(10, 3.8))
    try:
        ax.plot(freqs, mag_db, color="#d62728", linewidth=0.8, label="Magnitude Spectrum (Hann)")
        ax.set_title(f"FFT Magnitude Spectrum — {title_stem}")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Relative Magnitude (dB)")
        ax.set_xlim(0, sr / 2.0)
        ax.set_ylim(-100, 5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the standalone DSP analyzer CLI."""
    args = parse_args(argv)
    audio_path: Path = args.audio_path.expanduser()
    output_dir: Path = args.output_dir.expanduser()

    if args.n_fft <= 0 or args.hop_length <= 0 or args.n_mels <= 0:
        print("Error: --n-fft, --hop-length, and --n-mels must be positive integers.", file=sys.stderr)
        return 1

    try:
        y, sr, metrics = load_and_summarize(audio_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_path.stem

    print("=" * 56)
    print(f"Audio Analysis Report: {audio_path.name}")
    print("=" * 56)
    print(f"Audio Duration : {metrics['duration_sec']:.3f} s")
    print(f"Sample Rate    : {metrics['sample_rate']} Hz")
    print(f"Channels       : {metrics['channels']}")
    print(f"Samples (mono) : {metrics['samples']}")
    print(f"Peak Amplitude : {metrics['peak_amplitude']:.6f}")
    print(f"RMS Amplitude  : {metrics['rms_amplitude']:.6f}")
    print("=" * 56)

    saved_files: list[Path] = []

    waveform_path = output_dir / f"{stem}_waveform.png"
    save_waveform_plot(y, sr, waveform_path, audio_path.name)
    saved_files.append(waveform_path)

    mel_path = output_dir / f"{stem}_mel_spectrogram.png"
    save_mel_spectrogram_plot(
        y,
        sr,
        mel_path,
        audio_path.name,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
    )
    saved_files.append(mel_path)

    if not args.no_fft:
        fft_path = output_dir / f"{stem}_fft_spectrum.png"
        save_fft_spectrum_plot(y, sr, fft_path, audio_path.name)
        saved_files.append(fft_path)

    print("Saved visualizations:")
    for path in saved_files:
        print(f"  - {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
