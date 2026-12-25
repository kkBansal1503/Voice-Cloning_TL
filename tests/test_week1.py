"""Unit tests for Voice-Cloning_TL Week 1 audio & spectral analysis pipeline."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_io import load_wav, peak_normalize, resample_linear, save_wav, trim_silence  # noqa: E402
from spectral import (  # noqa: E402
    build_mel_filterbank,
    compute_fft,
    compute_log_mel_spectrogram,
    compute_stft,
    estimate_pitch_autocorr,
    find_top_spectral_peaks,
    summarize_audio,
)
from synthetic_audio import generate_harmonic_tones_sample, generate_speech_like_sample  # noqa: E402


class TestWeek1AudioPipeline(unittest.TestCase):
    def test_wav_roundtrip_and_resampling(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 0.5, int(0.5 * sr), endpoint=False)
        sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            save_wav(str(wav_path), sig, sr=sr)

            loaded, loaded_sr = load_wav(str(wav_path), target_sr=sr)
            self.assertEqual(loaded_sr, sr)
            self.assertEqual(len(loaded), len(sig))
            self.assertLess(float(np.max(np.abs(loaded - sig))), 1e-3)

            resampled, new_sr = load_wav(str(wav_path), target_sr=22050)
            self.assertEqual(new_sr, 22050)
            self.assertAlmostEqual(len(resampled) / new_sr, 0.5, delta=0.01)

    def test_normalize_and_trim_silence(self) -> None:
        sr = 22050
        speech = generate_speech_like_sample(sr=sr)
        norm = peak_normalize(speech, target_peak=0.90)
        self.assertAlmostEqual(float(np.max(np.abs(norm))), 0.90, places=3)

        trimmed, (start_idx, end_idx) = trim_silence(norm, top_db=30.0)
        self.assertGreater(start_idx, int(0.10 * sr))
        self.assertLess(end_idx, len(norm) - int(0.10 * sr))
        self.assertEqual(len(trimmed), end_idx - start_idx)

    def test_fft_exact_frequency_peaks_and_pitch(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        sig = (0.6 * np.sin(2.0 * np.pi * 440.0 * t) + 0.3 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)

        freqs, mag, _ = compute_fft(sig, sr)
        peaks = find_top_spectral_peaks(freqs, mag, k=2)
        self.assertEqual(len(peaks), 2)
        self.assertAlmostEqual(peaks[0], 440.0, delta=2.0)
        self.assertAlmostEqual(peaks[1], 880.0, delta=2.0)

        pitch = estimate_pitch_autocorr(sig, sr, fmin=100.0, fmax=600.0)
        self.assertAlmostEqual(pitch, 440.0, delta=5.0)

    def test_stft_and_log_mel_spectrogram(self) -> None:
        sr = 22050
        sig = generate_harmonic_tones_sample(sr=sr, duration_sec=1.0)
        times, freqs, stft_mag = compute_stft(sig, sr, n_fft=1024, hop_length=256)
        self.assertEqual(stft_mag.shape[0], 513)
        self.assertEqual(stft_mag.shape[1], len(times))
        self.assertEqual(len(freqs), 513)

        fb = build_mel_filterbank(sr=sr, n_fft=1024, n_mels=80, fmin=40.0, fmax=8000.0)
        self.assertEqual(fb.shape, (80, 513))
        self.assertGreaterEqual(float(np.min(fb)), 0.0)

        mel_times, mel_freqs, log_mel = compute_log_mel_spectrogram(sig, sr, n_mels=80)
        self.assertEqual(log_mel.shape, (80, len(mel_times)))
        self.assertEqual(len(mel_freqs), 80)
        self.assertGreaterEqual(float(np.min(log_mel)), -80.01)
        self.assertLessEqual(float(np.max(log_mel)), 0.01)

        summary = summarize_audio(sig, sr)
        self.assertGreater(summary.spectral_centroid_hz, 400.0)
        self.assertAlmostEqual(summary.duration_sec, 1.0, delta=0.01)

    def test_cli_analyzes_wav_and_exports_png(self) -> None:
        sr = 22050
        sig = generate_speech_like_sample(sr=sr)
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test_speech.wav"
            png_path = Path(tmpdir) / "dashboard.png"
            save_wav(str(wav_path), sig, sr=sr)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week1_audio_demo.py"),
                    "--input",
                    str(wav_path),
                    "--save-output",
                    str(png_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Audio Analysis Summary: test_speech.wav", proc.stdout)
            self.assertIn("Log-Mel shape:", proc.stdout)
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
