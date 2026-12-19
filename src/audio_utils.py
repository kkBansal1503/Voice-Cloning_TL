"""Audio saving, reference validation, and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.audio_preprocess import DEFAULT_SAMPLE_RATE, load_audio

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass(frozen=True)
class AudioValidationResult:
    """Result of validating a reference audio file for voice cloning."""

    valid: bool
    path: Path
    duration_sec: float
    sample_rate: int
    channels: int
    message: str


def validate_reference_audio(
    audio_path: str | Path,
    min_duration_sec: float = 3.0,
    max_duration_sec: float = 30.0,
    max_file_size_mb: float = 25.0,
) -> AudioValidationResult:
    """Validate format, size, and duration of a reference speaker clip."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        return AudioValidationResult(
            valid=False,
            path=path,
            duration_sec=0.0,
            sample_rate=0,
            channels=0,
            message=f"Unsupported audio format '{ext}'. Supported formats: {supported}.",
        )

    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    if size_mb == 0.0:
        return AudioValidationResult(
            valid=False,
            path=path,
            duration_sec=0.0,
            sample_rate=0,
            channels=0,
            message="Reference audio file is empty.",
        )
    if size_mb > max_file_size_mb:
        return AudioValidationResult(
            valid=False,
            path=path,
            duration_sec=0.0,
            sample_rate=0,
            channels=0,
            message=f"File size ({size_mb:.2f} MB) exceeds {max_file_size_mb:.1f} MB limit.",
        )

    try:
        info = sf.info(str(path))
        sr = int(info.samplerate)
        channels = int(info.channels)
        duration = float(info.duration)
    except RuntimeError:
        audio, sr = librosa.load(str(path), sr=None, mono=False)
        channels = 1 if audio.ndim == 1 else int(audio.shape[0])
        num_samples = audio.shape[-1] if audio.size > 0 else 0
        duration = num_samples / float(sr) if sr > 0 else 0.0

    if duration < min_duration_sec:
        return AudioValidationResult(
            valid=False,
            path=path,
            duration_sec=round(duration, 3),
            sample_rate=sr,
            channels=channels,
            message=(
                f"Reference clip is too short ({duration:.2f}s). "
                f"Provide at least {min_duration_sec:.1f}s (5-10s recommended)."
            ),
        )

    if duration > max_duration_sec:
        return AudioValidationResult(
            valid=False,
            path=path,
            duration_sec=round(duration, 3),
            sample_rate=sr,
            channels=channels,
            message=(
                f"Reference clip is too long ({duration:.2f}s). "
                f"Keep it under {max_duration_sec:.1f}s (5-10s recommended)."
            ),
        )

    note = "Valid reference audio."
    if duration < 5.0:
        note = "Valid, though 5-10 seconds of clean speech gives better voice similarity."

    return AudioValidationResult(
        valid=True,
        path=path,
        duration_sec=round(duration, 3),
        sample_rate=sr,
        channels=channels,
        message=note,
    )


def save_audio(
    audio: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
) -> Path:
    """Save a 1D or 2D NumPy waveform array to a .wav file."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    if audio.size == 0:
        raise ValueError("Cannot save an empty audio array.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clipped = np.clip(audio.astype(np.float32), -1.0, 1.0)
    sf.write(str(out_path), clipped, sample_rate)
    return out_path


def prepare_reference_wav(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Convert a reference audio file to mono WAV at ``target_sr`` with peak normalization."""
    src_path = Path(audio_path)
    audio, sr = load_audio(src_path, target_sr=target_sr, mono=True, normalize=True)

    if output_path is None:
        out_path = Path("outputs") / f"{src_path.stem}_prepared.wav"
    else:
        out_path = Path(output_path)

    return save_audio(audio, sr, out_path)
