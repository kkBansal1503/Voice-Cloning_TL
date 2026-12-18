"""Audio loading, resampling, normalization, and metadata helpers."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

DEFAULT_SAMPLE_RATE = 22050


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale audio waveform so its peak absolute amplitude reaches ``target_peak``."""
    if not 0.0 < target_peak <= 1.0:
        raise ValueError(f"target_peak must be in (0, 1], got {target_peak}.")

    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak == 0.0:
        return audio.astype(np.float32, copy=True)

    return (audio / peak * target_peak).astype(np.float32)


def trim_silence(audio: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Trim leading and trailing silence from a 1D waveform."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=True)

    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    if trimmed.size == 0:
        return audio.astype(np.float32, copy=True)
    return trimmed.astype(np.float32)


def load_audio(
    file_path: str | Path,
    target_sr: int | None = DEFAULT_SAMPLE_RATE,
    mono: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file, optionally resample/convert to mono, and normalize."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio, sr = librosa.load(str(path), sr=target_sr, mono=mono)
    if audio.size == 0:
        raise ValueError(f"Audio file contains no samples: {path}")

    if normalize:
        audio = normalize_audio(audio)
    else:
        audio = audio.astype(np.float32)

    return audio, int(sr)


def get_audio_metadata(audio: np.ndarray, sr: int) -> dict[str, float | int]:
    """Compute basic summary metrics for a loaded audio array."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")

    num_samples = int(audio.shape[-1])
    duration_sec = num_samples / float(sr)
    peak_amplitude = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    rms_energy = float(np.sqrt(np.mean(np.square(audio)))) if audio.size > 0 else 0.0

    return {
        "sample_rate": int(sr),
        "num_samples": num_samples,
        "duration_sec": round(duration_sec, 4),
        "peak_amplitude": round(peak_amplitude, 4),
        "rms_energy": round(rms_energy, 4),
    }
