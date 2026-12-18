"""Unit tests for Week 1 audio preprocessing and analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio_analysis import (
    analyze_audio,
    compare_speakers,
    compute_fft,
    compute_mel_spectrogram,
)
from src.audio_preprocess import (
    get_audio_metadata,
    load_audio,
    normalize_audio,
    trim_silence,
)


def _write_sine_wav(path: Path, freq_hz: float, sr: int = 22050, duration: float = 1.0) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    waveform = 0.4 * np.sin(2.0 * np.pi * freq_hz * t)
    sf.write(str(path), waveform, sr)
    return path


def test_normalize_audio_scales_peak_and_handles_silence() -> None:
    signal = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    norm = normalize_audio(signal, target_peak=0.95)
    assert np.isclose(np.max(np.abs(norm)), 0.95, atol=1e-5)

    silent = np.zeros(100, dtype=np.float32)
    norm_silent = normalize_audio(silent)
    assert np.allclose(norm_silent, 0.0)


def test_load_audio_resamples_and_converts_stereo(tmp_path: Path) -> None:
    wav_path = tmp_path / "stereo.wav"
    sr_orig = 44100
    t = np.linspace(0.0, 0.5, int(sr_orig * 0.5), endpoint=False, dtype=np.float32)
    left = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    right = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=1)
    sf.write(str(wav_path), stereo, sr_orig)

    audio, sr = load_audio(wav_path, target_sr=22050, mono=True, normalize=True)
    assert sr == 22050
    assert audio.ndim == 1
    assert np.isclose(np.max(np.abs(audio)), 0.95, atol=1e-4)

    meta = get_audio_metadata(audio, sr)
    assert meta["sample_rate"] == 22050
    assert 0.49 <= meta["duration_sec"] <= 0.51


def test_load_audio_errors_on_missing_or_empty_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "does_not_exist.wav")

    empty_wav = tmp_path / "empty.wav"
    sf.write(str(empty_wav), np.array([], dtype=np.float32), 22050)
    with pytest.raises(ValueError):
        load_audio(empty_wav)


def test_trim_silence_removes_leading_and_trailing_zeros() -> None:
    sr = 22050
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * 300.0 * t)
    padded = np.concatenate([np.zeros(sr // 2, dtype=np.float32), tone, np.zeros(sr // 2, dtype=np.float32)])
    trimmed = trim_silence(padded)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(tone) * 0.8


def test_compute_fft_identifies_dominant_frequency() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    audio = np.sin(2.0 * np.pi * 440.0 * t)
    freqs, mags_db = compute_fft(audio, sr)
    peak_freq = freqs[int(np.argmax(mags_db))]
    assert abs(peak_freq - 440.0) <= 2.0


def test_compute_mel_spectrogram_shape_and_values() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2.0 * np.pi * 330.0 * t)
    mel_db = compute_mel_spectrogram(audio, sr, n_mels=64)
    assert mel_db.shape[0] == 64
    assert mel_db.shape[1] > 1
    assert np.all(np.isfinite(mel_db))


def test_analyze_and_compare_create_png_outputs(tmp_path: Path) -> None:
    wav_a = _write_sine_wav(tmp_path / "voice_a.wav", 220.0)
    wav_b = _write_sine_wav(tmp_path / "voice_b.wav", 440.0)

    single_png = analyze_audio(wav_a, output_path=tmp_path / "single.png")
    assert single_png.is_file()
    assert single_png.stat().st_size > 0

    compare_png = compare_speakers(wav_a, wav_b, output_path=tmp_path / "compare.png")
    assert compare_png.is_file()
    assert compare_png.stat().st_size > 0
