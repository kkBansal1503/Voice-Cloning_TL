"""Unit tests for the Week 3 voice-cloning preprocessing and studio UI."""

from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.audio_analyzer import make_sample_wav
from src.studio_app import build_studio_app, generate_speech_and_plots
from src.voice_cloner import prepare_reference_audio, validate_text


def _write_noisy_speech_like_wav(path, sr=22050, duration=3.0, noise_amp=0.05):
    """Create a synthetic voice-like clip with constant background hiss."""
    clean_path = Path(path).with_name("clean_tmp.wav")
    make_sample_wav(str(clean_path), sample_rate=sr, duration=duration, base_freq=220.0)
    audio, _ = sf.read(clean_path, dtype="float32")
    clean_path.unlink(missing_ok=True)

    # Put quiet padding at the start so stationary noise estimation has a clear floor.
    pad = np.zeros(int(sr * 1.0), dtype=np.float32)
    full = np.concatenate([pad, audio])

    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, noise_amp, size=full.shape).astype(np.float32)
    noisy = np.clip(full + noise, -0.98, 0.98)
    sf.write(path, noisy, sr, subtype="PCM_16")
    return path


class _StubCloner:
    """Lightweight stand-in that skips downloading XTTS weights during unit tests."""

    def synthesize(self, text, reference_wav, out_dir, language="en", apply_denoise=False):
        clean_text = validate_text(text)
        prepared_ref, ref_stats = prepare_reference_audio(
            reference_wav,
            out_dir=out_dir,
            apply_denoise=apply_denoise,
        )
        gen_path = Path(out_dir) / "generated.wav"
        shutil.copy2(prepared_ref, gen_path)
        return {
            "generated_wav": str(gen_path),
            "reference_wav": prepared_ref,
            "device": "stub",
            "model_name": f"stub-xtts ({len(clean_text)} chars, {language})",
            "ref_stats": ref_stats,
            "gen_duration_s": ref_stats["duration_s"],
            "denoised": bool(apply_denoise),
        }


def test_validate_text_rejects_empty_and_whitespace():
    with pytest.raises(ValueError, match="enter some text"):
        validate_text("")
    with pytest.raises(ValueError, match="enter some text"):
        validate_text("   \n\t  ")
    assert validate_text("  Hello world  ") == "Hello world"


def test_prepare_reference_audio_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        prepare_reference_audio(str(tmp_path / "does_not_exist.wav"), out_dir=tmp_path)


def test_prepare_reference_audio_corrupt_file(tmp_path):
    bad_file = tmp_path / "corrupt.wav"
    bad_file.write_text("not really a wav file")
    with pytest.raises(ValueError, match="Could not read"):
        prepare_reference_audio(str(bad_file), out_dir=tmp_path)


def test_prepare_reference_audio_silent_file(tmp_path):
    silent_wav = tmp_path / "silent.wav"
    sf.write(silent_wav, np.zeros(22050 * 3, dtype=np.float32), 22050, subtype="PCM_16")
    with pytest.raises(ValueError, match="silent"):
        prepare_reference_audio(str(silent_wav), out_dir=tmp_path)


def test_prepare_reference_audio_too_short(tmp_path):
    short_wav = tmp_path / "short.wav"
    make_sample_wav(str(short_wav), duration=0.4)
    with pytest.raises(ValueError, match="too short"):
        prepare_reference_audio(str(short_wav), out_dir=tmp_path)


def test_prepare_reference_audio_denoise_reduces_noise_floor(tmp_path):
    noisy_wav = _write_noisy_speech_like_wav(tmp_path / "noisy.wav", noise_amp=0.05)

    raw_path, raw_stats = prepare_reference_audio(
        str(noisy_wav), out_dir=tmp_path / "raw", apply_denoise=False
    )
    denoised_path, denoised_stats = prepare_reference_audio(
        str(noisy_wav), out_dir=tmp_path / "denoised", apply_denoise=True
    )

    assert Path(raw_path).is_file()
    assert Path(denoised_path).is_file()
    assert raw_stats["denoised"] is False
    assert denoised_stats["denoised"] is True

    raw_audio, sr = sf.read(raw_path, dtype="float32")
    den_audio, _ = sf.read(denoised_path, dtype="float32")

    raw_floor_rms = float(np.sqrt(np.mean(raw_audio[: int(sr * 0.8)] ** 2)))
    den_floor_rms = float(np.sqrt(np.mean(den_audio[: int(sr * 0.8)] ** 2)))
    assert den_floor_rms < raw_floor_rms


def test_generate_speech_and_plots_error_handling(tmp_path):
    stub = _StubCloner()
    ref_out, gen_out, plot_out, status = generate_speech_and_plots(
        reference_audio=None,
        text="Hello there",
        cloner=stub,
        runs_dir=tmp_path,
    )
    assert (ref_out, gen_out, plot_out) == (None, None, None)
    assert "**Error:**" in status

    sample_wav = make_sample_wav(str(tmp_path / "ref.wav"), duration=2.5)
    ref_out, gen_out, plot_out, status = generate_speech_and_plots(
        reference_audio=sample_wav,
        text="   ",
        cloner=stub,
        runs_dir=tmp_path,
    )
    assert (ref_out, gen_out, plot_out) == (None, None, None)
    assert "**Error:**" in status


def test_generate_speech_and_plots_creates_comparison_plot(tmp_path):
    stub = _StubCloner()
    sample_wav = make_sample_wav(str(tmp_path / "ref.wav"), duration=2.5)

    ref_out, gen_out, plot_out, status = generate_speech_and_plots(
        reference_audio=sample_wav,
        text="Testing the interactive studio plot pipeline.",
        language="en",
        apply_denoise=False,
        cloner=stub,
        runs_dir=tmp_path / "runs",
    )

    assert Path(ref_out).is_file()
    assert Path(gen_out).is_file()
    assert Path(plot_out).is_file()
    assert "**Done**" in status


def test_build_studio_app_succeeds():
    demo = build_studio_app(cloner=_StubCloner())
    assert demo is not None

