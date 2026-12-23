import math
from pathlib import Path

from src.audio.loader import (
    AudioData,
    AudioLoadError,
    SUPPORTED_FORMATS,
)


def _validate_duration_limits(
    min_duration: float,
    max_duration: float,
) -> None:
    """Check that duration limits are valid."""

    if not math.isfinite(min_duration) or not math.isfinite(max_duration):
        raise ValueError("Duration limits must be finite.")

    if min_duration <= 0 or max_duration <= 0:
        raise ValueError("Duration limits must be positive.")

    if min_duration > max_duration:
        raise ValueError(
            "Minimum duration cannot exceed maximum duration."
        )


def validate_audio_file(
    file_path: str | Path,
    min_duration: float = 1.0,
    max_duration: float = 30.0,
) -> None:
    """Validate an audio file's path, format and duration settings."""

    path = Path(file_path)

    if not path.exists():
        raise AudioLoadError(f"Audio file not found: {path}")

    if not path.is_file():
        raise AudioLoadError(f"Path is not a file: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise AudioLoadError(
            f"Unsupported audio format: {path.suffix}"
        )

    _validate_duration_limits(min_duration, max_duration)


def validate_audio_data(
    audio: AudioData,
    min_duration: float = 1.0,
    max_duration: float = 30.0,
) -> None:
    """Validate metadata of already-loaded audio."""

    _validate_duration_limits(min_duration, max_duration)

    if audio.waveform.size == 0:
        raise AudioLoadError("Audio contains no samples.")

    if audio.waveform.ndim not in (1, 2):
        raise AudioLoadError("Invalid waveform dimensions.")

    if audio.sample_rate <= 0:
        raise AudioLoadError("Invalid sample rate.")

    if not math.isfinite(audio.duration) or audio.duration <= 0:
        raise AudioLoadError("Invalid audio duration.")

    if audio.duration < min_duration:
        raise AudioLoadError(
            f"Audio is too short: {audio.duration:.2f} seconds."
        )

    if audio.duration > max_duration:
        raise AudioLoadError(
            f"Audio is too long: {audio.duration:.2f} seconds."
        )

    expected_channels = (
        1 if audio.waveform.ndim == 1 else audio.waveform.shape[0]
    )

    if audio.channels != expected_channels:
        raise AudioLoadError("Channel metadata does not match waveform.")