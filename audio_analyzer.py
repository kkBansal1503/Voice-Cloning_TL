import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def analyze_audio(
    audio_path: str,
    zoom_start: float = 1.0,
    zoom_duration: float = 0.05,
    sr_target: int = 22050,
    output_dir: str = "plots",
) -> Path:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # 1. Load audio (mono, resampled) & normalize peak volume to 0.9
    y, sr = librosa.load(path, sr=sr_target, mono=True)
    duration = len(y) / sr
    y_norm = y / (np.max(np.abs(y)) + 1e-9) * 0.9

    print(f"File: {path}")
    print(f"Sample rate: {sr} Hz | Samples: {len(y)} | Duration: {duration:.2f}s")
    print(f"Original min/max: {y.min():.3f} / {y.max():.3f}")

    # Safely clamp the zoom window inside the audio duration
    actual_zoom_dur = min(zoom_duration, duration)
    zoom_start = max(0.0, min(zoom_start, duration - actual_zoom_dur))
    zoom_end = zoom_start + actual_zoom_dur

    start_idx = int(zoom_start * sr)
    end_idx = int(zoom_end * sr)
    segment = y_norm[start_idx:end_idx]
    t_zoom = np.arange(start_idx, end_idx) / sr

    # 2. Compute FFT on the zoomed slice (with Hann window to reduce edge artifacts)
    window = np.hanning(len(segment))
    fft_vals = np.fft.rfft(segment * window)
    fft_freqs = np.fft.rfftfreq(len(segment), d=1.0 / sr)
    fft_mag = np.abs(fft_vals)

    # 3. Compute Mel-spectrogram (dB) for the full clip
    n_fft = 2048
    hop_length = 512
    mel = librosa.feature.melspectrogram(
        y=y_norm, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=128, fmax=8000
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # 4. Plot all 4 views in one figure
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), constrained_layout=True)
    fig.suptitle(f"Audio Analysis — {path.name}", fontsize=14, fontweight="bold")

    # Panel 1: Full waveform + shaded zoom marker
    librosa.display.waveshow(y_norm, sr=sr, color="steelblue", ax=axes[0])
    axes[0].axvspan(zoom_start, zoom_end, color="orange", alpha=0.35, label="Zoom window")
    axes[0].set_title("1. Full Waveform (Normalized, Time Domain)")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].legend(loc="upper right")

    # Panel 2: Zoomed raw-sample waveform
    axes[1].plot(t_zoom, segment, color="darkorange", linewidth=1.2)
    axes[1].set_title(f"2. Zoomed Waveform ({zoom_start:.2f}s to {zoom_end:.2f}s, Raw Samples)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: FFT magnitude spectrum of the zoomed slice (0–4000 Hz)
    axes[2].plot(fft_freqs, fft_mag, color="seagreen", linewidth=1.2)
    axes[2].set_xlim(0, 4000)
    axes[2].set_title(f"3. FFT Spectrum of Zoomed Slice ({zoom_start:.2f}s–{zoom_end:.2f}s)")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude")
    axes[2].grid(True, alpha=0.3)

    # Panel 4: Mel-spectrogram (dB) of the full clip
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=8000,
        cmap="magma",
        ax=axes[3],
    )
    axes[3].set_title("4. Mel-Spectrogram (Full Clip, dB Scale)")
    axes[3].set_xlabel("Time (seconds)")
    axes[3].set_ylabel("Frequency (Hz)")
    fig.colorbar(img, ax=axes[3], format="%+2.0f dB")

    # Save PNG for reports/README and display interactively
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / f"{path.stem}_analysis.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to: {out_path}")

    plt.show()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a .wav file: full waveform, zoomed waveform, FFT, and Mel-spectrogram."
    )
    parser.add_argument(
        "audio_path",
        nargs="?",
        default="voice_data/cmu_us_awb_arctic/wav/arctic_a0001.wav",
        help="Path to the .wav audio file",
    )
    parser.add_argument(
        "--zoom-start",
        type=float,
        default=1.0,
        help="Start time (in seconds) for the zoomed waveform & FFT slice",
    )
    parser.add_argument(
        "--zoom-duration",
        type=float,
        default=0.05,
        help="Length (in seconds) of the zoomed window",
    )
    args = parser.parse_args()

    analyze_audio(
        audio_path=args.audio_path,
        zoom_start=args.zoom_start,
        zoom_duration=args.zoom_duration,
    )


if __name__ == "__main__":
    main()