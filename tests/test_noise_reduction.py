"""Unit tests for Week 3 noise reduction and Gradio studio handlers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import app
from src.noise_reduction import denoise_audio_file, reduce_noise_waveform
from src.voice_cloning import VoiceCloner


def _write_noisy_wav(path: Path, duration_sec: float = 5.5, sr: int = 22050) -> Path:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # 2 seconds of background noise followed by speech-like harmonic bursts.
    noise = rng.normal(0.0, 0.08, size=t.shape).astype(np.float32)
    tone = 0.45 * np.sin(2.0 * np.pi * 220.0 * t)
    mask = (t >= 1.5).astype(np.float32)
    sf.write(str(path), noise + tone * mask, sr)
    return path


class _FakeTTSEngine:
    def tts_to_file(self, text: str, speaker_wav: str, language: str, file_path: str) -> None:
        sr = 22050
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        wave = 0.4 * np.sin(2.0 * np.pi * 260.0 * t)
        sf.write(file_path, wave, sr)


def test_reduce_noise_waveform_lowers_noise_floor() -> None:
    sr = 22050
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    noise = rng.normal(0.0, 0.06, size=t.shape).astype(np.float32)
    signal = np.zeros_like(t)
    signal[sr:] = 0.5 * np.sin(2.0 * np.pi * 300.0 * t[sr:])
    noisy = noise + signal

    cleaned = reduce_noise_waveform(noisy, sr=sr, prop_decrease=0.85)
    assert cleaned.shape == noisy.shape
    noise_rms_before = float(np.sqrt(np.mean(np.square(noisy[:sr]))))
    noise_rms_after = float(np.sqrt(np.mean(np.square(cleaned[:sr]))))
    assert noise_rms_after < noise_rms_before

    bypassed = reduce_noise_waveform(noisy, sr=sr, prop_decrease=0.0)
    assert np.isclose(np.max(np.abs(bypassed)), 0.95, atol=1e-4)

    with pytest.raises(ValueError):
        reduce_noise_waveform(np.array([], dtype=np.float32), sr=sr)
    with pytest.raises(ValueError):
        reduce_noise_waveform(noisy, sr=sr, prop_decrease=1.5)


def test_denoise_audio_file_preserves_original(tmp_path: Path) -> None:
    orig_wav = _write_noisy_wav(tmp_path / "noisy.wav")
    orig_bytes = orig_wav.read_bytes()

    denoised_wav = denoise_audio_file(orig_wav, output_path=tmp_path / "clean.wav")
    assert denoised_wav.is_file()
    assert orig_wav.read_bytes() == orig_bytes
    info = sf.info(str(denoised_wav))
    assert info.samplerate == 22050
    assert info.channels == 1


def test_process_reference_preview_with_and_without_denoise(tmp_path: Path) -> None:
    orig_wav = _write_noisy_wav(tmp_path / "sample.wav")

    orig, denoised, plot, status = app.process_reference_preview(
        str(orig_wav), apply_denoise=True, denoise_strength=0.8, output_dir=tmp_path / "out"
    )
    assert orig == str(orig_wav)
    assert denoised is not None and Path(denoised).is_file()
    assert plot is not None and Path(plot).is_file()
    assert "Noise reduction: applied" in status

    orig2, denoised2, plot2, status2 = app.process_reference_preview(
        str(orig_wav), apply_denoise=False, output_dir=tmp_path / "out"
    )
    assert orig2 == str(orig_wav)
    assert denoised2 is None
    assert plot2 is not None and Path(plot2).is_file()
    assert "Noise reduction: off" in status2

    none_res = app.process_reference_preview(None, True, 0.8, output_dir=tmp_path / "out")
    assert none_res[0] is None
    assert "Please upload or record" in none_res[3]


def test_synthesize_studio_end_to_end_with_mock_cloner(tmp_path: Path) -> None:
    orig_wav = _write_noisy_wav(tmp_path / "ref.wav")
    mock_cloner = VoiceCloner(device="cpu", tts_engine=_FakeTTSEngine())

    orig, denoised, cloned, plot, status = app.synthesize_studio(
        str(orig_wav),
        "Testing Week 3 interactive studio pipeline.",
        language="en",
        apply_denoise=True,
        denoise_strength=0.75,
        consent_confirmed=True,
        apply_watermark=True,
        cloner=mock_cloner,
        output_dir=tmp_path / "studio_out",
    )

    assert orig == str(orig_wav)
    assert denoised is not None and Path(denoised).is_file()
    assert cloned is not None and Path(cloned).is_file()
    assert plot is not None and Path(plot).is_file()
    assert "Synthesis complete" in status
    assert "xtts_v2" in status
    assert "enabled (strength=0.75)" in status
    assert "consent confirmed" in status

    # Empty text validation returns helpful message without crashing.
    _, _, bad_cloned, _, bad_status = app.synthesize_studio(
        str(orig_wav),
        "   ",
        consent_confirmed=True,
        cloner=mock_cloner,
        output_dir=tmp_path / "studio_out",
    )
    assert bad_cloned is None
    assert "enter target text" in bad_status.lower()


def test_build_studio_ui_creates_gradio_blocks() -> None:
    demo = app.build_studio_ui(cloner=VoiceCloner(device="cpu", tts_engine=_FakeTTSEngine()))
    assert isinstance(demo, app.gr.Blocks)
