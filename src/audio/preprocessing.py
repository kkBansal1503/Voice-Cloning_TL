import librosa
import numpy as np

from src.audio.loader import AudioData, AudioLoadError


def convert_to_mono(audio: AudioData) -> AudioData:
    """Convert stereo or multichannel audio to mono."""

    if audio.waveform.ndim == 1:
        return audio

    mono_waveform = librosa.to_mono(audio.waveform)

    return AudioData(
        waveform=mono_waveform,
        sample_rate=audio.sample_rate,
        channels=1,
        duration=audio.duration,
        file_path=audio.file_path,
    )


def resample_audio(
    audio: AudioData,
    target_sample_rate: int = 22050,
) -> AudioData:
    """Convert audio to the requested sample rate."""

    if target_sample_rate <= 0:
        raise ValueError("Target sample rate must be positive.")

    if audio.sample_rate == target_sample_rate:
        return audio

    waveform = librosa.resample(
        audio.waveform,
        orig_sr=audio.sample_rate,
        target_sr=target_sample_rate,
        axis=-1,
    )

    return AudioData(
        waveform=waveform,
        sample_rate=target_sample_rate,
        channels=audio.channels,
        duration=len(waveform.T) / target_sample_rate,
        file_path=audio.file_path,
    )


def normalize_audio(audio: AudioData) -> AudioData:
    """Normalize audio amplitude to a peak value of 1.0."""

    waveform = audio.waveform.astype(np.float32)

    peak = np.max(np.abs(waveform))

    if peak == 0:
        raise AudioLoadError("Cannot normalize silent audio.")

    normalized_waveform = waveform / peak

    return AudioData(
        waveform=normalized_waveform,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        duration=audio.duration,
        file_path=audio.file_path,
    )