"""Plot and save single-speaker or side-by-side audio analysis."""

from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from features import FMAX, HOP_LENGTH


def recording_label(path: Path):
    """Use the speaker directory for standard CMU ARCTIC layouts."""
    folder = path.parent.parent.name if path.parent.name.lower() == "wav" else path.parent.name
    return f"{folder}_{path.stem}" if folder else path.stem


def plot_analyses(analyses, output_dir, show=False):
    """Render four plots per recording on shared scales."""
    # Shared time/FFT scales make the comparison more meaningful.
    duration_max = max(a[-1]["duration"] for a in analyses)
    fft_max = max(float(np.max(a[4])) for a in analyses)
    fft_top = max(0.0, fft_max + 3)
    fig, axes = plt.subplots(
        4, len(analyses), figsize=(8 * len(analyses), 12),
        squeeze=False, constrained_layout=True
    )

    for col, (path, y, sr, freqs, mag_db, mel_db, times, f0, stats) in enumerate(analyses):
        label = recording_label(path)

        # 1. Waveform
        ax = axes[0, col]
        librosa.display.waveshow(y, sr=sr, ax=ax, color="#1f77b4")
        ax.set(title=f"{label} — Waveform", xlabel="Time (s)",
               ylabel="Amplitude", xlim=(0, duration_max), ylim=(-1, 1))

        # 2. FFT
        ax = axes[1, col]
        ax.plot(freqs, mag_db, color="#d62728", linewidth=0.8)
        ax.set(title=f"{label} — FFT", xlabel="Frequency (Hz)",
               ylabel="Magnitude (dB re full scale)", xlim=(0, FMAX),
               ylim=(-120, fft_top))
        ax.grid(alpha=0.3)

        # 3. Mel-spectrogram (same fmax as the feature computation)
        ax = axes[2, col]
        img = librosa.display.specshow(
            mel_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time",
            y_axis="mel", fmax=min(FMAX, sr / 2), ax=ax, cmap="magma",
            vmin=-80, vmax=0
        )
        ax.set(title=f"{label} — Mel-spectrogram", xlim=(0, duration_max))
        fig.colorbar(img, ax=ax, label="dB relative to clip peak")

        # 4. Pitch contour; gaps correspond to unvoiced frames.
        ax = axes[3, col]
        ax.plot(times, f0, color="#2ca02c", linewidth=1)
        ax.set(title=f"{label} — Estimated pitch (F0)", xlabel="Time (s)",
               ylabel="Frequency (Hz)", xlim=(0, duration_max),
               ylim=(50, 520))
        ax.grid(alpha=0.3)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [recording_label(a[0]) for a in analyses]
    out_path = output_dir / ("_vs_".join(names) + "_analysis.png")
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path
