from pathlib import Path
import subprocess
import tempfile

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGET_SR = 22050
MIN_ACTIVE_SECONDS = 1.5
MAX_REF_SECONDS = 20.0


def standardize_to_wav(input_path: str, out_wav: str, sr: int = TARGET_SR) -> str:
    """Decode any supported audio (.wav, .mp3, .flac, .ogg, .m4a) to mono PCM WAV via ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", str(sr),
        "-t", str(MAX_REF_SECONDS),
        str(out_wav),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise ValueError(f"Could not decode audio file. Ensure it is valid audio and ffmpeg is installed.")
    return str(out_wav)


def load_and_prepare_audio(
    filepath: str,
    target_sr: int = TARGET_SR,
    trim_db: float = 25.0,
) -> tuple[np.ndarray, int, float]:
    """Load mono audio, trim leading/trailing silence, peak-normalize, and return active duration."""
    try:
        y, sr = librosa.load(filepath, sr=target_sr, mono=True)
    except Exception as exc:
        raise ValueError(f"Failed to read audio: {exc}") from exc

    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Audio clip is empty or contains invalid samples.")

    y_trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
    active_dur = float(len(y_trimmed) / sr)

    peak = float(np.max(np.abs(y_trimmed))) if y_trimmed.size else 0.0
    if peak < 1e-4 or active_dur < MIN_ACTIVE_SECONDS:
        raise ValueError(
            f"Reference audio has too little audible speech ({active_dur:.2f}s active). "
            f"Provide at least {MIN_ACTIVE_SECONDS:.1f}s of clear speech."
        )

    y_norm = y_trimmed / peak
    return y_norm.astype(np.float32), sr, active_dur


def compute_log_mel(y: np.ndarray, sr: int = TARGET_SR, n_mels: int = 80) -> np.ndarray:
    """Compute an 80-band log-Mel spectrogram scaled relative to peak (max = 0 dB)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=n_mels
    )
    return librosa.power_to_db(mel, ref=np.max)


def build_comparison_plot(
    ref_path: str,
    cloned_path: str,
    out_png: str,
    cosine_sim: float | None = None,
) -> tuple[str, float, float]:
    """Generate a 2x2 side-by-side Waveform + locked-scale Log-Mel Spectrogram PNG."""
    y_ref, sr, ref_dur = load_and_prepare_audio(ref_path)
    y_cln, _, cln_dur = load_and_prepare_audio(cloned_path)

    mel_ref = compute_log_mel(y_ref, sr)
    mel_cln = compute_log_mel(y_cln, sr)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)

    # Row 1: Waveforms
    librosa.display.waveshow(y_ref, sr=sr, ax=axes[0, 0], color="#1f77b4")
    axes[0, 0].set_title(f"Reference Waveform ({ref_dur:.2f}s active)")
    axes[0, 0].set_ylim(-1.05, 1.05)
    axes[0, 0].set_ylabel("Amplitude")

    librosa.display.waveshow(y_cln, sr=sr, ax=axes[0, 1], color="#d62728")
    axes[0, 1].set_title(f"Cloned Waveform ({cln_dur:.2f}s active)")
    axes[0, 1].set_ylim(-1.05, 1.05)
    axes[0, 1].set_ylabel("")

    # Row 2: Locked-scale Log-Mel Spectrograms ([-80, 0] dB)
    img_ref = librosa.display.specshow(
        mel_ref, sr=sr, hop_length=512, x_axis="time", y_axis="mel",
        vmin=-80.0, vmax=0.0, cmap="magma", ax=axes[1, 0],
    )
    axes[1, 0].set_title("Reference Log-Mel Spectrogram")

    img_cln = librosa.display.specshow(
        mel_cln, sr=sr, hop_length=512, x_axis="time", y_axis="mel",
        vmin=-80.0, vmax=0.0, cmap="magma", ax=axes[1, 1],
    )
    axes[1, 1].set_title("Cloned Log-Mel Spectrogram")
    axes[1, 1].set_ylabel("")

    fig.colorbar(img_cln, ax=axes[1, :].tolist(), format="%+2.0f dB", pad=0.02)

    title = "Reference vs. Cloned Speech Analysis (22.05 kHz, 80 Mel Bands)"
    if cosine_sim is not None:
        title += f"  |  Speaker Cosine Similarity: {cosine_sim:.3f}"
    fig.suptitle(title, fontsize=13, fontweight="bold")

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return str(out_png), ref_dur, cln_dur