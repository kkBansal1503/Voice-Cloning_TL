"""Digital audio visualization: waveforms, FFT spectra, and Mel-spectrograms."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib
import numpy as np

# Use non-interactive backend so plotting works reliably in CLI and tests.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.audio_preprocess import (  # noqa: E402
    DEFAULT_SAMPLE_RATE,
    get_audio_metadata,
    load_audio,
)

DEFAULT_OUTPUT_DIR = Path("outputs")


def compute_fft(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided FFT frequencies (Hz) and magnitude spectrum (dB)."""
    if audio.size == 0:
        raise ValueError("Cannot compute FFT of an empty audio signal.")
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")

    window = np.hanning(len(audio))
    windowed = audio * window
    spectrum = np.fft.rfft(windowed)
    # Scale by coherent gain of Hann window for interpretable relative magnitudes.
    magnitudes = np.abs(spectrum) / (np.sum(window) / 2.0)
    magnitudes_db = 20.0 * np.log10(np.maximum(magnitudes, 1e-10))
    frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    return frequencies, magnitudes_db


def compute_mel_spectrogram(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
) -> np.ndarray:
    """Compute log-power Mel-spectrogram in decibels."""
    if audio.size == 0:
        raise ValueError("Cannot compute Mel-spectrogram of an empty audio signal.")

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    return librosa.power_to_db(mel_power, ref=np.max)


def _plot_waveform_ax(ax: plt.Axes, audio: np.ndarray, sr: int, title: str) -> None:
    times = np.arange(len(audio)) / float(sr)
    ax.plot(times, audio, color="#1f77b4", linewidth=0.7)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.3)


def _plot_fft_ax(
    ax: plt.Axes,
    frequencies: np.ndarray,
    magnitudes_db: np.ndarray,
    title: str,
    max_freq: float = 8000.0,
) -> None:
    mask = frequencies <= max_freq
    visible_mags = magnitudes_db[mask]
    ax.plot(frequencies[mask], visible_mags, color="#d95f02", linewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    if visible_mags.size > 0:
        peak_db = float(np.max(visible_mags))
        ax.set_ylim(peak_db - 90.0, peak_db + 5.0)
    ax.grid(alpha=0.3)


def _plot_melspec_ax(
    fig: plt.Figure,
    ax: plt.Axes,
    mel_db: np.ndarray,
    sr: int,
    hop_length: int,
    title: str,
) -> None:
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax,
        cmap="magma",
    )
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")


def analyze_audio(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = 128,
    max_freq: float = 8000.0,
) -> Path:
    """Load a .wav clip and save waveform, FFT, and Mel-spectrogram plots."""
    src_path = Path(audio_path)
    audio, sr = load_audio(src_path, target_sr=target_sr, mono=True, normalize=True)

    frequencies, magnitudes_db = compute_fft(audio, sr)
    hop_length = 512
    mel_db = compute_mel_spectrogram(audio, sr, hop_length=hop_length, n_mels=n_mels)

    if output_path is None:
        out_path = DEFAULT_OUTPUT_DIR / f"{src_path.stem}_analysis.png"
    else:
        out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    _plot_waveform_ax(axes[0], audio, sr, f"Waveform — {src_path.name}")
    _plot_fft_ax(axes[1], frequencies, magnitudes_db, f"FFT Frequency Spectrum — {src_path.name}", max_freq=max_freq)
    _plot_melspec_ax(fig, axes[2], mel_db, sr, hop_length, f"Mel-Spectrogram — {src_path.name}")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def compare_speakers(
    audio_path_a: str | Path,
    audio_path_b: str | Path,
    output_path: str | Path | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = 128,
    max_freq: float = 8000.0,
) -> Path:
    """Plot two voice samples side-by-side to compare pitch and timbre."""
    path_a = Path(audio_path_a)
    path_b = Path(audio_path_b)
    name_a = label_a or path_a.stem
    name_b = label_b or path_b.stem

    audio_a, sr_a = load_audio(path_a, target_sr=target_sr, mono=True, normalize=True)
    audio_b, sr_b = load_audio(path_b, target_sr=target_sr, mono=True, normalize=True)

    freqs_a, mags_a = compute_fft(audio_a, sr_a)
    freqs_b, mags_b = compute_fft(audio_b, sr_b)

    hop_length = 512
    mel_a = compute_mel_spectrogram(audio_a, sr_a, hop_length=hop_length, n_mels=n_mels)
    mel_b = compute_mel_spectrogram(audio_b, sr_b, hop_length=hop_length, n_mels=n_mels)

    if output_path is None:
        out_path = DEFAULT_OUTPUT_DIR / f"compare_{path_a.stem}_vs_{path_b.stem}.png"
    else:
        out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True)
    for col, (name, audio, sr, freqs, mags, mel) in enumerate(
        [
            (name_a, audio_a, sr_a, freqs_a, mags_a, mel_a),
            (name_b, audio_b, sr_b, freqs_b, mags_b, mel_b),
        ]
    ):
        _plot_waveform_ax(axes[0, col], audio, sr, f"Waveform — {name}")
        _plot_fft_ax(axes[1, col], freqs, mags, f"FFT Spectrum — {name}", max_freq=max_freq)
        _plot_melspec_ax(fig, axes[2, col], mel, sr, hop_length, f"Mel-Spectrogram — {name}")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze .wav audio clips (waveform, FFT, Mel-spectrogram)."
    )
    parser.add_argument("audio", type=Path, help="Path to primary .wav audio clip.")
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional second .wav clip for side-by-side speaker comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .png image path (defaults to outputs/<name>.png).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Target sample rate in Hz (default: {DEFAULT_SAMPLE_RATE}).",
    )
    parser.add_argument(
        "--n-mels",
        type=int,
        default=128,
        help="Number of Mel frequency bands (default: 128).",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    audio, sr = load_audio(args.audio, target_sr=args.sr)
    meta = get_audio_metadata(audio, sr)
    print(
        f"Loaded {args.audio} | sr={meta['sample_rate']} Hz | "
        f"duration={meta['duration_sec']}s | rms={meta['rms_energy']}"
    )

    if args.compare is not None:
        audio_b, sr_b = load_audio(args.compare, target_sr=args.sr)
        meta_b = get_audio_metadata(audio_b, sr_b)
        print(
            f"Loaded {args.compare} | sr={meta_b['sample_rate']} Hz | "
            f"duration={meta_b['duration_sec']}s | rms={meta_b['rms_energy']}"
        )
        saved_path = compare_speakers(
            args.audio,
            args.compare,
            output_path=args.output,
            target_sr=args.sr,
            n_mels=args.n_mels,
        )
    else:
        saved_path = analyze_audio(
            args.audio,
            output_path=args.output,
            target_sr=args.sr,
            n_mels=args.n_mels,
        )

    print(f"Saved analysis plot to {saved_path}")


if __name__ == "__main__":
    main()
