import numpy as np
import pytest

from src.audio.loader import AudioData, AudioLoadError
from src.audio.validator import (
    validate_audio_file,
    validate_audio_data,
)


def create_audio(duration=5.0, sample_rate=22050):
    """Create sample AudioData for testing."""

    waveform = np.zeros(int(duration * sample_rate))

    return AudioData(
        waveform=waveform,
        sample_rate=sample_rate,
        channels=1,
        duration=duration,
        file_path="test.wav",
    )


def test_valid_audio_file(tmp_path):
    file_path = tmp_path / "sample.wav"
    file_path.write_bytes(b"dummy")

    validate_audio_file(file_path)


def test_missing_audio_file():
    with pytest.raises(AudioLoadError, match="not found"):
        validate_audio_file("missing.wav")


def test_unsupported_audio_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("not audio")

    with pytest.raises(AudioLoadError, match="Unsupported"):
        validate_audio_file(file_path)


def test_invalid_duration_limits(tmp_path):
    file_path = tmp_path / "sample.wav"
    file_path.write_bytes(b"dummy")

    with pytest.raises(ValueError):
        validate_audio_file(file_path, min_duration=10, max_duration=5)


def test_valid_audio_data():
    audio = create_audio(duration=5)

    validate_audio_data(audio)


def test_audio_too_short():
    audio = create_audio(duration=0.5)

    with pytest.raises(AudioLoadError, match="too short"):
        validate_audio_data(audio)


def test_audio_too_long():
    audio = create_audio(duration=35)

    with pytest.raises(AudioLoadError, match="too long"):
        validate_audio_data(audio)

def test_invalid_duration_limits_in_audio_data():
    audio = create_audio(duration=5)

    with pytest.raises(ValueError):
        validate_audio_data(
            audio,
            min_duration=10,
            max_duration=5,
        )


def test_invalid_sample_rate():
    audio = create_audio()
    audio.sample_rate = 0

    with pytest.raises(AudioLoadError, match="sample rate"):
        validate_audio_data(audio)


def test_invalid_channel_metadata():
    audio = create_audio()

    audio.waveform = np.zeros((2, 22050))
    audio.channels = 1
    audio.duration = 1.0

    with pytest.raises(AudioLoadError, match="Channel metadata"):
        validate_audio_data(audio)


def test_invalid_audio_duration():
    audio = create_audio()
    audio.duration = float("nan")

    with pytest.raises(AudioLoadError, match="duration"):
        validate_audio_data(audio)