import numpy as np
import pytest

from src.audio.loader import AudioData, AudioLoadError
from src.audio.preprocessing import (
    convert_to_mono,
    resample_audio,
    normalize_audio,
)


def create_audio(
    duration=2.0,
    sample_rate=22050,
    channels=1,
):
    samples = int(duration * sample_rate)

    if channels == 1:
        waveform = np.random.uniform(-0.5, 0.5, samples)
    else:
        waveform = np.random.uniform(
            -0.5, 0.5, (channels, samples)
        )

    return AudioData(
        waveform=waveform.astype(np.float32),
        sample_rate=sample_rate,
        channels=channels,
        duration=duration,
        file_path="test.wav",
    )


def test_convert_stereo_to_mono():
    audio = create_audio(channels=2)

    processed = convert_to_mono(audio)

    assert processed.channels == 1
    assert processed.waveform.ndim == 1
    assert processed.sample_rate == audio.sample_rate


def test_mono_audio_remains_mono():
    audio = create_audio(channels=1)

    processed = convert_to_mono(audio)

    assert processed.channels == 1
    assert processed.waveform.ndim == 1


def test_resample_audio():
    audio = create_audio(sample_rate=44100)

    processed = resample_audio(audio, target_sample_rate=22050)

    assert processed.sample_rate == 22050
    assert processed.waveform.shape[-1] == 44100


def test_resample_same_rate():
    audio = create_audio(sample_rate=22050)

    processed = resample_audio(audio, target_sample_rate=22050)

    assert processed.sample_rate == audio.sample_rate


def test_invalid_target_sample_rate():
    audio = create_audio()

    with pytest.raises(ValueError):
        resample_audio(audio, target_sample_rate=0)


def test_normalize_audio():
    audio = create_audio()

    processed = normalize_audio(audio)

    assert np.max(np.abs(processed.waveform)) == pytest.approx(1.0)
    assert processed.waveform.dtype == np.float32


def test_normalize_silent_audio():
    audio = create_audio()
    audio.waveform = np.zeros_like(audio.waveform)

    with pytest.raises(AudioLoadError, match="silent"):
        normalize_audio(audio)