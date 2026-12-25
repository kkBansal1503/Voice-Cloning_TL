from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

SUPPORTED_EXTENSIONS = {".wav", ".mp3"}
DEFAULT_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80
FMAX = 8000


def _decode_with_ffmpeg(in_path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"Could not decode '{in_path.name}' natively and 'ffmpeg' is not installed on PATH. "
            "Run 'pip install -U soundfile' (v0.11+ includes native MP3 decoding) or install ffmpeg."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            "ffmpeg", "-y", "-i", str(in_path),
            "-ac", "1",
            "-ar", str(target_sr),
            "-sample_fmt", "s16",
            str(tmp_wav),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to decode '{in_path.name}':\n{result.stderr}")
        return librosa.load(str(tmp_wav), sr=target_sr, mono=True)


def load_and_preprocess(
    audio_path: str | Path,
    target_sr: int = DEFAULT_SR,
    trim_db: float = 25.0,
) -> tuple[np.ndarray, int]:
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}' for '{path.name}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    except Exception:
        y, sr = _decode_with_ffmpeg(path, target_sr)

    y_trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
    if len(y_trimmed) == 0:
        raise ValueError(f"Audio '{path.name}' is silent after trimming (top_db={trim_db}).")

    peak = float(np.max(np.abs(y_trimmed)))
    if peak > 0:
        y_trimmed = y_trimmed / peak

    return y_trimmed, sr


def compute_log_mel(
    y: np.ndarray,
    sr: int,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    fmax: int = FMAX,
) -> np.ndarray:
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
        power=2.0,
    )
    return librosa.power_to_db(mel_power, ref=np.max)


def plot_single(audio_path: Path, out_path: Path, sr_target: int, trim_db: float) -> None:
    y, sr = load_and_preprocess(audio_path, target_sr=sr_target, trim_db=trim_db)
    mel_db = compute_log_mel(y, sr)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [1, 2]})

    librosa.display.waveshow(y, sr=sr, ax=axes[0], color="#1f77b4")
    axes[0].set_title(f"{audio_path.stem} ({audio_path.suffix.lower()}) — Waveform ({len(y) / sr:.2f}s)")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmax=FMAX,
        vmin=-80.0,
        vmax=0.0,
        cmap="magma",
        ax=axes[1],
    )
    axes[1].set_title(f"Log-Mel Spectrogram (n_fft={N_FFT}, hop={HOP_LENGTH}, n_mels={N_MELS})")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")

    fig.subplots_adjust(left=0.09, right=0.87, top=0.92, bottom=0.10, hspace=0.38)
    cbar_ax = fig.add_axes([0.89, 0.10, 0.02, 0.48])
    fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Saved single-clip analysis ({len(y) / sr:.2f}s @ {sr} Hz) -> '{out_path}'")


def plot_comparison(
    audio_a: Path,
    audio_b: Path,
    out_path: Path,
    sr_target: int,
    trim_db: float,
) -> None:
    clips = [
        (audio_a, *load_and_preprocess(audio_a, target_sr=sr_target, trim_db=trim_db)),
        (audio_b, *load_and_preprocess(audio_b, target_sr=sr_target, trim_db=trim_db)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), gridspec_kw={"height_ratios": [1, 2]})
    img = None

    for col, (path, y, sr) in enumerate(clips):
        mel_db = compute_log_mel(y, sr)

        librosa.display.waveshow(y, sr=sr, ax=axes[0, col], color="#1f77b4")
        axes[0, col].set_title(f"{path.stem} — Waveform ({len(y) / sr:.2f}s)")
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].set_xlabel("Time (s)")
        axes[0, col].set_ylabel("Amplitude" if col == 0 else "")

        img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmax=FMAX,
            vmin=-80.0,
            vmax=0.0,
            cmap="magma",
            ax=axes[1, col],
        )
        axes[1, col].set_title(f"{path.stem} — Log-Mel Spectrogram")
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylabel("Frequency (Hz)" if col == 0 else "")

    fig.subplots_adjust(left=0.07, right=0.89, top=0.92, bottom=0.10, wspace=0.18, hspace=0.30)
    cbar_ax = fig.add_axes([0.91, 0.10, 0.018, 0.50])
    fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Saved two-speaker comparison -> '{out_path}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and compare .wav or .mp3 voice clips using waveforms and log-Mel spectrograms."
    )
    parser.add_argument("audio", help="Path to primary .wav or .mp3 audio file.")
    parser.add_argument("--compare", default=None, help="Optional second .wav or .mp3 file to compare side by side.")
    parser.add_argument("--out", default="outputs/my_voice_mel.png", help="Output path for the generated PNG plot.")
    parser.add_argument("--sr", type=int, default=DEFAULT_SR, help=f"Target sample rate in Hz (default: {DEFAULT_SR}).")
    parser.add_argument("--trim-db", type=float, default=25.0, help="Silence trimming threshold in dB (default: 25.0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    primary = Path(args.audio)
    out_path = Path(args.out)

    if args.compare:
        plot_comparison(primary, Path(args.compare), out_path, args.sr, args.trim_db)
    else:
        plot_single(primary, out_path, args.sr, args.trim_db)


if __name__ == "__main__":
    main()