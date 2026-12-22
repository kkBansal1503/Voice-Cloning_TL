"""Unit tests for Week 2 audio utilities and voice cloning pipeline."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio_utils import (
    prepare_reference_wav,
    save_audio,
    validate_reference_audio,
)
from src.voice_cloning import VoiceCloner


def _write_wav(path: Path, duration_sec: float, sr: int = 22050, stereo: bool = False) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    mono = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    data = np.stack([mono, mono * 0.5], axis=1) if stereo else mono
    sf.write(str(path), data, sr)
    return path


class _FakeTTSEngine:
    """Minimal mock of Coqui TTS.api.TTS for offline testing."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def tts_to_file(self, text: str, speaker_wav: str, language: str, file_path: str) -> None:
        self.calls.append(
            {
                "text": text,
                "speaker_wav": speaker_wav,
                "language": language,
                "file_path": file_path,
            }
        )
        _write_wav(Path(file_path), duration_sec=2.0, sr=24000)


def test_validate_reference_audio_cases(tmp_path: Path) -> None:
    good_wav = _write_wav(tmp_path / "good.wav", duration_sec=6.0)
    res = validate_reference_audio(good_wav)
    assert res.valid is True
    assert 5.9 <= res.duration_sec <= 6.1

    short_ok = _write_wav(tmp_path / "short_ok.wav", duration_sec=3.5)
    res_short_ok = validate_reference_audio(short_ok)
    assert res_short_ok.valid is True
    assert "5-10 seconds" in res_short_ok.message

    too_short = _write_wav(tmp_path / "too_short.wav", duration_sec=1.5)
    res_too_short = validate_reference_audio(too_short)
    assert res_too_short.valid is False
    assert "too short" in res_too_short.message

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    res_bad_ext = validate_reference_audio(bad_ext)
    assert res_bad_ext.valid is False
    assert "Unsupported audio format" in res_bad_ext.message

    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    res_empty = validate_reference_audio(empty_wav)
    assert res_empty.valid is False
    assert "empty" in res_empty.message.lower()

    with pytest.raises(FileNotFoundError):
        validate_reference_audio(tmp_path / "missing.wav")


def test_save_and_prepare_reference_wav(tmp_path: Path) -> None:
    raw = np.array([1.5, -1.5, 0.2], dtype=np.float32)
    saved = save_audio(raw, 22050, tmp_path / "nested" / "clipped.wav")
    loaded, sr = sf.read(str(saved))
    assert sr == 22050
    assert np.max(np.abs(loaded)) <= 1.0

    with pytest.raises(ValueError):
        save_audio(np.array([], dtype=np.float32), 22050, tmp_path / "bad.wav")

    stereo_44k = _write_wav(tmp_path / "stereo.wav", duration_sec=5.0, sr=44100, stereo=True)
    prepared = prepare_reference_wav(stereo_44k, output_path=tmp_path / "prep.wav", target_sr=22050)
    info = sf.info(str(prepared))
    assert info.samplerate == 22050
    assert info.channels == 1


def test_voice_cloner_pipeline_with_mock_engine(tmp_path: Path) -> None:
    ref_wav = _write_wav(tmp_path / "speaker.wav", duration_sec=5.5, sr=44100, stereo=True)
    fake_engine = _FakeTTSEngine()
    cloner = VoiceCloner(device="cpu", tts_engine=fake_engine)

    out_wav = tmp_path / "out" / "cloned.wav"
    result = cloner.clone_voice(
        reference_audio=ref_wav,
        text="Hello from Week 2 voice cloning!",
        output_path=out_wav,
        language="en",
    )

    assert result.output_path == out_wav
    assert out_wav.is_file()
    assert result.duration_sec == 2.0
    assert result.language == "en"
    assert len(fake_engine.calls) == 1
    assert fake_engine.calls[0]["text"] == "Hello from Week 2 voice cloning!"

    prepared_info = sf.info(fake_engine.calls[0]["speaker_wav"])
    assert prepared_info.samplerate == 22050
    assert prepared_info.channels == 1


def test_voice_cloner_validation_and_missing_tts_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_wav = _write_wav(tmp_path / "speaker.wav", duration_sec=5.5)
    cloner = VoiceCloner(device="cpu", tts_engine=_FakeTTSEngine())

    with pytest.raises(ValueError, match="empty"):
        cloner.clone_voice(ref_wav, "   ")

    short_wav = _write_wav(tmp_path / "short.wav", duration_sec=1.0)
    with pytest.raises(ValueError, match="too short"):
        cloner.clone_voice(short_wav, "Valid text")

    real_import = builtins.__import__

    def _block_tts_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "TTS.api":
            raise ImportError("No module named 'TTS'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tts_import)
    unloaded_cloner = VoiceCloner(device="cpu")
    with pytest.raises(RuntimeError, match="coqui-tts"):
        unloaded_cloner.clone_voice(ref_wav, "Valid text", output_path=tmp_path / "x.wav")


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/week2_voice_cloning_mvp.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
