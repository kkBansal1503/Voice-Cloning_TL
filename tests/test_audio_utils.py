"""Offline deterministic unit tests for DSP utilities and core engine smoke checks.

All tests run without internet access, personal recordings, or XTTS model downloads.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio_utils import (
    AudioProcessingError,
    ProvenanceMetadata,
    apply_subtle_watermark,
    bytes_to_mono_wav,
    clean_audio,
    compute_mel_db,
    embed_wav_provenance,
    export_wav_with_provenance,
    read_wav_provenance,
    wav_bytes_from_array,
)
from src.tts_engine import InvalidInputError, VoiceCloneEngine


def _make_sine_wave(
    freq_hz: float = 440.0,
    duration_sec: float = 0.8,
    sr: int = 16000,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Create a deterministic mono float32 sine wave."""
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _encode_wav_bytes(data: np.ndarray, sr: int) -> bytes:
    """Encode a NumPy waveform into in-memory PCM_16 WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_wav_bytes_to_mono_conversion() -> None:
    """WAV bytes decode cleanly to 1-D mono float32 audio at requested rate."""
    sr = 16000
    sine = _make_sine_wave(freq_hz=440.0, duration_sec=0.5, sr=sr)
    raw = _encode_wav_bytes(sine, sr)

    out, out_sr = bytes_to_mono_wav(raw, target_sr=sr)

    assert out_sr == sr
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert out.size == sine.size
    assert np.all(np.isfinite(out))


def test_stereo_to_mono_conversion() -> None:
    """Stereo WAV input is averaged down to a 1-D mono waveform."""
    sr = 16000
    left = _make_sine_wave(freq_hz=440.0, duration_sec=0.5, sr=sr, amplitude=0.6)
    right = _make_sine_wave(freq_hz=660.0, duration_sec=0.5, sr=sr, amplitude=0.4)
    stereo = np.stack([left, right], axis=1)
    raw = _encode_wav_bytes(stereo, sr)

    out, out_sr = bytes_to_mono_wav(raw, target_sr=sr)

    expected = 0.5 * (left + right)
    assert out_sr == sr
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert out.size == left.size
    assert np.allclose(out, expected, atol=1e-3)


def test_sample_rate_resampling() -> None:
    """Audio is resampled accurately to the requested target sample rate."""
    orig_sr = 16000
    target_sr = 24000
    duration_sec = 0.5
    sine = _make_sine_wave(freq_hz=330.0, duration_sec=duration_sec, sr=orig_sr)
    raw = _encode_wav_bytes(sine, orig_sr)

    out, out_sr = bytes_to_mono_wav(raw, target_sr=target_sr)

    expected_len = int(round(duration_sec * target_sr))
    assert out_sr == target_sr
    assert out.dtype == np.float32
    assert abs(out.size - expected_len) <= 2
    assert np.all(np.isfinite(out))


def test_float32_output_bounds_validation() -> None:
    """Float32 outputs stay strictly finite and bounded inside [-1.0, 1.0]."""
    sr = 22050
    # Construct a float32 WAV with amplitude > 1.0 to verify normalization.
    loud = _make_sine_wave(freq_hz=500.0, duration_sec=0.3, sr=sr, amplitude=1.4)
    buf = io.BytesIO()
    sf.write(buf, loud, sr, format="WAV", subtype="FLOAT")

    out, out_sr = bytes_to_mono_wav(buf.getvalue(), target_sr=sr)

    assert out_sr == sr
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0


def test_clean_audio_reduces_noise_and_trims_silence() -> None:
    """clean_audio returns finite float32 mono audio and trims outer silence."""
    sr = 22050
    rng = np.random.default_rng(42)
    silence = np.zeros(int(sr * 0.4), dtype=np.float32)
    tone = _make_sine_wave(freq_hz=440.0, duration_sec=0.6, sr=sr, amplitude=0.6)
    noise = rng.normal(0.0, 0.005, size=tone.size).astype(np.float32)
    signal = np.concatenate([silence, tone + noise, silence])

    cleaned = clean_audio(signal, sr=sr, denoise=True, top_db=25)

    assert cleaned.ndim == 1
    assert cleaned.dtype == np.float32
    assert np.all(np.isfinite(cleaned))
    assert 0 < cleaned.size < signal.size


def test_clean_audio_non_empty_trimming_guard() -> None:
    """Pure silence must never return an empty array after trimming."""
    sr = 16000
    silent = np.zeros(int(sr * 0.25), dtype=np.float32)

    cleaned = clean_audio(silent, sr=sr, denoise=True, top_db=20)

    assert cleaned.ndim == 1
    assert cleaned.dtype == np.float32
    assert cleaned.size > 0
    assert np.all(np.isfinite(cleaned))


def test_clean_audio_handles_very_short_signal() -> None:
    """Very short waveforms are processed safely without crashing."""
    sr = 16000
    short = np.array([0.0, 0.2, -0.2, 0.1], dtype=np.float32)

    cleaned = clean_audio(short, sr=sr, denoise=True, top_db=25)

    assert cleaned.dtype == np.float32
    assert cleaned.size > 0
    assert np.all(np.isfinite(cleaned))


def test_compute_mel_db_shape_and_validity() -> None:
    """Mel-spectrogram has expected bin dimension and finite peak-referenced dB values."""
    sr = 22050
    n_mels = 80
    tone = _make_sine_wave(freq_hz=440.0, duration_sec=1.0, sr=sr)

    mel_db = compute_mel_db(tone, sr=sr, n_fft=2048, hop_length=512, n_mels=n_mels)

    assert mel_db.ndim == 2
    assert mel_db.shape[0] == n_mels
    assert mel_db.shape[1] > 0
    assert np.all(np.isfinite(mel_db))
    assert float(np.max(mel_db)) == pytest.approx(0.0, abs=1e-4)


def test_wav_pcm16_encoding_and_decoding_roundtrip() -> None:
    """wav_bytes_from_array writes valid PCM_16 WAV bytes readable by SoundFile."""
    sr = 24000
    tone = _make_sine_wave(freq_hz=523.25, duration_sec=0.4, sr=sr, amplitude=0.5)

    wav_bytes = wav_bytes_from_array(tone, sr=sr)
    assert wav_bytes[:4] == b"RIFF"

    with io.BytesIO(wav_bytes) as buf:
        info = sf.info(buf)
        assert info.format == "WAV"
        assert info.subtype == "PCM_16"
        assert info.samplerate == sr
        assert info.channels == 1

    decoded, decoded_sr = bytes_to_mono_wav(wav_bytes, target_sr=sr)
    assert decoded_sr == sr
    assert decoded.dtype == np.float32
    assert decoded.size == tone.size
    assert np.allclose(decoded, tone, atol=1e-3)


def test_invalid_and_corrupted_audio_handling() -> None:
    """Empty or corrupted byte payloads raise AudioProcessingError."""
    with pytest.raises(AudioProcessingError):
        bytes_to_mono_wav(b"", target_sr=24000)

    with pytest.raises(AudioProcessingError):
        bytes_to_mono_wav(b"not-a-valid-audio-file-12345", target_sr=24000)

    with pytest.raises(AudioProcessingError):
        bytes_to_mono_wav(_encode_wav_bytes(_make_sine_wave(), 16000), target_sr=0)


def test_empty_and_nonfinite_waveform_handling() -> None:
    """Empty or NaN/Inf waveforms raise AudioProcessingError across DSP helpers."""
    empty = np.array([], dtype=np.float32)
    with_nan = np.array([0.1, np.nan, 0.2], dtype=np.float32)
    with_inf = np.array([0.1, np.inf, 0.2], dtype=np.float32)

    for bad in (empty, with_nan, with_inf):
        with pytest.raises(AudioProcessingError):
            clean_audio(bad, sr=16000)
        with pytest.raises(AudioProcessingError):
            compute_mel_db(bad, sr=16000)
        with pytest.raises(AudioProcessingError):
            wav_bytes_from_array(bad, sr=16000)


def test_provenance_metadata_preserves_pcm16_playback() -> None:
    """RIFF/INFO provenance embedding preserves SoundFile playback compatibility."""
    sr = 22050
    tone = _make_sine_wave(freq_hz=440.0, duration_sec=0.3, sr=sr)
    meta = ProvenanceMetadata(backend="demo_passthrough", language="English")

    raw_wav = wav_bytes_from_array(tone, sr)
    tagged_wav = embed_wav_provenance(raw_wav, meta)
    parsed = read_wav_provenance(tagged_wav)

    assert "ISFT" in parsed
    assert "demo_passthrough" in parsed["ISFT"]
    assert "ICMT" in parsed

    decoded, decoded_sr = bytes_to_mono_wav(tagged_wav, target_sr=sr)
    assert decoded_sr == sr
    assert decoded.size == tone.size


def test_optional_watermark_does_not_mutate_input() -> None:
    """Optional subtle watermark returns a modified copy without altering input."""
    sr = 22050
    tone = _make_sine_wave(freq_hz=440.0, duration_sec=0.3, sr=sr)
    snapshot = tone.copy()

    tagged = apply_subtle_watermark(tone, sr=sr)

    assert np.array_equal(tone, snapshot)
    assert tagged.dtype == np.float32
    assert tagged.shape == tone.shape
    assert not np.array_equal(tagged, tone)

    wav_bytes, summary = export_wav_with_provenance(
        tone,
        sr,
        ProvenanceMetadata(backend="demo_passthrough"),
        embed_metadata=True,
        apply_watermark=True,
    )
    assert summary["watermark_applied"] is True
    assert summary["tamper_proof"] is False
    assert wav_bytes[:4] == b"RIFF"


def test_demo_passthrough_engine_smoke(tmp_path: Path) -> None:
    """demo_passthrough returns a safe copy without needing internet or models."""
    sr = 22050
    tone = _make_sine_wave(freq_hz=440.0, duration_sec=0.4, sr=sr)
    out_file = tmp_path / "nested" / "demo_out.wav"

    engine = VoiceCloneEngine(backend="demo_passthrough")
    result = engine.synthesize(
        text="Offline smoke test.",
        reference_audio=tone,
        reference_sr=sr,
        language="English",
        output_path=out_file,
    )

    assert result.backend == "demo_passthrough"
    assert result.mode == "demo_passthrough"
    assert result.sample_rate == 22050
    assert result.audio.dtype == np.float32
    assert np.allclose(result.audio, tone, atol=1e-6)
    assert result.audio is not tone
    assert out_file.is_file()
    assert out_file.stat().st_size > 0

    with pytest.raises(InvalidInputError):
        engine.synthesize(text="   ", reference_audio=tone, reference_sr=sr, language="English")
