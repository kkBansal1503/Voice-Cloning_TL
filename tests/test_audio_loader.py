
import numpy as np
import pytest
import soundfile as sf

from src.audio.loader import AudioLoadError, load_audio


def test_load_mono_wav(tmp_path):
    """Test loading a mono WAV file."""

    sample_rate = 22050
    waveform = np.random.uniform(-0.5, 0.5, sample_rate)

    file_path = tmp_path / "mono.wav"
    sf.write(file_path, waveform, sample_rate)

    audio = load_audio(file_path)

    assert audio.sample_rate == sample_rate
    assert audio.channels == 1
    assert audio.duration == pytest.approx(1.0, abs=0.01)
    assert audio.waveform.ndim == 1


def test_load_stereo_wav(tmp_path):
    """Test loading a stereo WAV file."""

    sample_rate = 44100
    waveform = np.random.uniform(
        -0.5, 0.5, (sample_rate, 2)
    )

    file_path = tmp_path / "stereo.wav"
    sf.write(file_path, waveform, sample_rate)

    audio = load_audio(file_path)

    assert audio.sample_rate == sample_rate
    assert audio.channels == 2
    assert audio.waveform.ndim == 2
    assert audio.waveform.shape[0] == 2


def test_missing_file():
    """Test handling of a missing audio file."""

    with pytest.raises(AudioLoadError, match="not found"):
        load_audio("nonexistent.wav")


def test_unsupported_format(tmp_path):
    """Test rejection of unsupported formats."""

    file_path = tmp_path / "document.txt"
    file_path.write_text("This is not an audio file.")

    with pytest.raises(AudioLoadError, match="Unsupported"):
        load_audio(file_path)
