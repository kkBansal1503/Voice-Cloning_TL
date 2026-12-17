"""
Week 1 Audio DSP Module: Load .wav audio and visualize Waveforms + Log-Mel Spectrograms.
Supports single-clip analysis and side-by-side two-speaker comparison with a clean shared colorbar.
"""

import argparse
from pathlib import Path
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt


def load_and_prepare_audio(
    filepath: str,
    target_sr: int = 22050,
    trim_db: float = 25.0,
) -> tuple[np.ndarray, int]:
    """Load audio as mono float32, trim leading/trailing silence, and peak-normalize."""
    # Load and resample to a consistent rate so FFT/Mel bins mean the same thing across clips
    y, sr = librosa.load(filepath, sr=target_sr, mono=True)

    # Remove dead air at the start/end so plots focus on active speech
    y_trimmed, _ = librosa.effects.trim(y, top_db=trim_db)

    # Peak-normalize to [-1, 1] so louder recordings don't skew visual comparisons
    peak = np.max(np.abs(y_trimmed))
    if peak > 0:
        y_trimmed = y_trimmed / peak

    return y_trimmed, sr


def compute_log_mel_spectrogram(
    y: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmax: int = 8000,
) -> np.ndarray:
    """Compute an 80-band log-Mel spectrogram in decibels (dB)."""
    # Step 1: Compute STFT power and project onto Mel filterbank
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
        power=2.0,
    )

    # Step 2: Convert power to decibels relative to the clip's peak energy (max = 0 dB)
    mel_db = librosa.power_to_db(mel_power, ref=np.max)
    return mel_db


def plot_single_clip(
    audio_path: str,
    output_path: str,
    sr: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmax: int = 8000,
) -> None:
    """Plot and save aligned waveform and Mel-spectrogram for a single .wav file."""
    y, sr = load_and_prepare_audio(audio_path, target_sr=sr)
    mel_db = compute_log_mel_spectrogram(y, sr, n_fft, hop_length, n_mels, fmax)

    duration = len(y) / sr
    print(f"Loaded '{audio_path}' | sr={sr} Hz | duration={duration:.2f}s | mel_shape={mel_db.shape}")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 2]},
    )

    # Top panel: Time-domain waveform
    librosa.display.waveshow(y, sr=sr, ax=axes[0], color="#1f77b4")
    axes[0].set_title(f"Waveform — {Path(audio_path).name}")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1.05, 1.05)

    # Bottom panel: Log-Mel spectrogram
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=fmax,
        vmin=-80.0,
        vmax=0.0,
        cmap="magma",
        ax=axes[1],
    )
    axes[1].set_title(f"Log-Mel Spectrogram (n_fft={n_fft}, hop={hop_length}, n_mels={n_mels})")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_xlabel("Time (s)")

    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.subplots_adjust(left=0.09, right=0.96, top=0.93, bottom=0.10, hspace=0.28)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to '{output_path}'")


def plot_comparison(
    path_a: str,
    path_b: str,
    output_path: str,
    label_a: str = "Speaker A",
    label_b: str = "Speaker B",
    sr: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmax: int = 8000,
) -> None:
    """Generate a 2x2 side-by-side comparison with identical amplitude and dB scales."""
    clips = [
        (label_a, *load_and_prepare_audio(path_a, target_sr=sr)),
        (label_b, *load_and_prepare_audio(path_b, target_sr=sr)),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 7),
        gridspec_kw={"height_ratios": [1, 2]},
    )
    img = None

    for col, (label, y, clip_sr) in enumerate(clips):
        mel_db = compute_log_mel_spectrogram(y, clip_sr, n_fft, hop_length, n_mels, fmax)

        # Row 0: Waveform
        librosa.display.waveshow(y, sr=clip_sr, ax=axes[0, col], color="#1f77b4")
        axes[0, col].set_title(f"{label} — Waveform ({len(y) / clip_sr:.2f}s)")
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].set_ylabel("Amplitude" if col == 0 else "")

        # Row 1: Log-Mel Spectrogram (locked vmin/vmax for apples-to-apples energy reading)
        img = librosa.display.specshow(
            mel_db,
            sr=clip_sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmax=fmax,
            vmin=-80.0,
            vmax=0.0,
            cmap="magma",
            ax=axes[1, col],
        )
        axes[1, col].set_title(f"{label} — Log-Mel Spectrogram")
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylabel("Frequency (Hz)" if col == 0 else "")

    # Leave room on the right for the shared colorbar without triggering tight_layout warnings
    fig.subplots_adjust(
        left=0.07,
        right=0.89,
        top=0.93,
        bottom=0.10,
        wspace=0.18,
        hspace=0.28,
    )
    cbar_ax = fig.add_axes([0.91, 0.10, 0.018, 0.52])
    fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot to '{output_path}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mel-spectrograms from .wav clips.")
    parser.add_argument("wav_path", help="Path to the primary .wav file")
    parser.add_argument("--compare", help="Optional second .wav file for side-by-side comparison")
    parser.add_argument("--out", default="outputs/spectrogram.png", help="Output PNG path")
    parser.add_argument("--sr", type=int, default=22050, help="Target sample rate (Hz)")
    parser.add_argument("--n-fft", type=int, default=1024, help="FFT window size in samples")
    parser.add_argument("--hop", type=int, default=256, help="Hop length between frames")
    parser.add_argument("--mels", type=int, default=80, help="Number of Mel frequency bands")
    args = parser.parse_args()

    if args.compare:
        plot_comparison(
            args.wav_path,
            args.compare,
            args.out,
            label_a=Path(args.wav_path).stem,
            label_b=Path(args.compare).stem,
            sr=args.sr,
            n_fft=args.n_fft,
            hop_length=args.hop,
            n_mels=args.mels,
        )
    else:
        plot_single_clip(
            args.wav_path,
            args.out,
            sr=args.sr,
            n_fft=args.n_fft,
            hop_length=args.hop,
            n_mels=args.mels,
        )


if __name__ == "__main__":
    main()