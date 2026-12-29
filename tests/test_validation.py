"""Unit tests for Week 4 responsible-AI safeguards and input validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import app
from src.audio_utils import validate_reference_audio
from src.safety import (
    add_audible_watermark,
    embed_wav_disclosure,
    read_wav_disclosure,
    require_consent,
)
from src.voice_cloning import VoiceCloner


def _write_tone_wav(path: Path, duration_sec: float = 5.0, sr: int = 22050, stereo: bool = False) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
    data = np.stack([wave, wave], axis=1) if stereo else wave
    sf.write(str(path), data, sr)
    return path


class _FakeTTSEngine:
    def __init__(self) -> None:
        self.called = False

    def tts_to_file(self, text: str, speaker_wav: str, language: str, file_path: str) -> None:
        self.called = True
        _write_tone_wav(Path(file_path), duration_sec=2.0, sr=22050)


def test_require_consent() -> None:
    require_consent(True)
    with pytest.raises(ValueError, match="Consent confirmation is required"):
        require_consent(False)


def test_add_audible_watermark_extends_audio_safely(tmp_path: Path) -> None:
    mono_wav = _write_tone_wav(tmp_path / "mono.wav", duration_sec=2.0)
    orig_dur = sf.info(str(mono_wav)).duration

    marked = add_audible_watermark(mono_wav, output_path=tmp_path / "mono_wm.wav", position="start")
    marked_info = sf.info(str(marked))
    assert marked_info.samplerate == 22050
    assert marked_info.duration > orig_dur + 0.3

    stereo_wav = _write_tone_wav(tmp_path / "stereo.wav", duration_sec=1.5, stereo=True)
    marked_end = add_audible_watermark(stereo_wav, output_path=tmp_path / "stereo_wm.wav", position="end")
    end_info = sf.info(str(marked_end))
    assert end_info.channels == 2
    assert end_info.duration > 1.8

    with pytest.raises(ValueError):
        add_audible_watermark(mono_wav, position="middle")
    with pytest.raises(FileNotFoundError):
        add_audible_watermark(tmp_path / "missing.wav")


def test_embed_and_read_wav_disclosure(tmp_path: Path) -> None:
    wav = _write_tone_wav(tmp_path / "cloned.wav", duration_sec=2.0)
    disc_path = embed_wav_disclosure(
        wav,
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        language="en",
        audible_watermark=True,
        consent_confirmed=True,
    )
    assert disc_path.is_file()
    data = read_wav_disclosure(disc_path)
    assert data["ai_generated"] is True
    assert data["audio_file"] == "cloned.wav"
    assert data["audible_watermark"] is True
    assert data["consent_confirmed"] is True
    assert "do not guarantee misuse prevention" in data["limitations"]

    with pytest.raises(FileNotFoundError):
        read_wav_disclosure(tmp_path / "nope.disclosure.json")


def test_studio_blocks_generation_without_consent(tmp_path: Path) -> None:
    ref = _write_tone_wav(tmp_path / "ref.wav", duration_sec=5.5)
    fake_engine = _FakeTTSEngine()
    cloner = VoiceCloner(device="cpu", tts_engine=fake_engine)

    _, _, cloned, _, status = app.synthesize_studio(
        str(ref),
        "Should not synthesize without consent.",
        consent_confirmed=False,
        cloner=cloner,
        output_dir=tmp_path / "out",
    )
    assert cloned is None
    assert "Consent confirmation is required" in status
    assert fake_engine.called is False


def test_studio_writes_watermark_and_disclosure_sidecar(tmp_path: Path) -> None:
    ref = _write_tone_wav(tmp_path / "ref.wav", duration_sec=5.5)
    fake_engine = _FakeTTSEngine()
    cloner = VoiceCloner(device="cpu", tts_engine=fake_engine)

    _, _, cloned, plot, status = app.synthesize_studio(
        str(ref),
        "Authorized test synthesis.",
        apply_denoise=False,
        consent_confirmed=True,
        apply_watermark=True,
        cloner=cloner,
        output_dir=tmp_path / "out",
    )
    assert cloned is not None and Path(cloned).is_file()
    assert plot is not None and Path(plot).is_file()
    assert sf.info(cloned).duration > 2.3

    disc_path = Path(cloned).with_suffix(".disclosure.json")
    assert disc_path.is_file()
    disc = read_wav_disclosure(disc_path)
    assert disc["ai_generated"] is True
    assert disc["audible_watermark"] is True
    assert "audible watermark=enabled" in status


def test_validate_reference_audio_boundaries(tmp_path: Path) -> None:
    exact_3s = _write_tone_wav(tmp_path / "exact3.wav", duration_sec=3.0)
    res_3s = validate_reference_audio(exact_3s, min_duration_sec=3.0)
    assert res_3s.valid is True

    oversized_check = validate_reference_audio(exact_3s, max_file_size_mb=0.01)
    assert oversized_check.valid is False
    assert "exceeds" in oversized_check.message

    unsupported = tmp_path / "clip.mp4"
    unsupported.write_bytes(b"fake")
    res_unsup = validate_reference_audio(unsupported)
    assert res_unsup.valid is False
    assert "Unsupported audio format" in res_unsup.message
