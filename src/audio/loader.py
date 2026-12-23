
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


SUPPORTED_FORMATS = {".wav", ".mp3", ".flac"}


class AudioLoadError(Exception):
    """Raised when an audio file cannot be loaded."""


@dataclass
class AudioData:
    """Stores loaded audio and its basic metadata."""

    waveform: np.ndarray
    sample_rate: int
    channels: int
    duration: float
    file_path: str


def load_audio(file_path: str | Path) -> AudioData:
    """
    Load an audio file without changing its sample rate
    or converting stereo audio to mono.

    Args:
        file_path: Path to the input audio file.

    Returns:
        AudioData containing waveform and metadata.

    Raises:
        AudioLoadError: If the file is missing, unsupported,
                        empty, or cannot be decoded.
    """

    path = Path(file_path)

    if not path.exists():
        raise AudioLoadError(f"Audio file not found: {path}")

    if not path.is_file():
        raise AudioLoadError(f"Path is not a file: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise AudioLoadError(
            f"Unsupported audio format: {path.suffix}"
        )

    try:
        waveform, sample_rate = librosa.load(
            path,
            sr=None,
            mono=False
        )

    except Exception as error:
        raise AudioLoadError(
            f"Could not load audio file: {error}"
        ) from error

    if waveform.size == 0:
        raise AudioLoadError("Audio file contains no samples.")

    if waveform.ndim not in (1, 2):
        raise AudioLoadError("Unexpected audio waveform dimensions.")

    channels = 1 if waveform.ndim == 1 else waveform.shape[0]

    duration = waveform.shape[-1] / sample_rate

    return AudioData(
        waveform=waveform,
        sample_rate=sample_rate,
        channels=channels,
        duration=duration,
        file_path=str(path.resolve())
    )
