import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.denoise import (
    compare_denoised,
    compute_rms_change_db,
    denoise_audio_file,
    estimate_noise_sample,
    main,
    reduce_noise,
)


def _write_pcm16_wav(path, signal, sr, channels=1):
    """Write a float array in [-1, 1] to a 16-bit PCM WAV file."""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)

    if channels == 2 and pcm.ndim == 1:
        pcm = np.column_stack((pcm, pcm)).ravel()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestDenoise(unittest.TestCase):
    def test_reduce_noise_lowers_noise_floor_and_improves_snr(self):
        sr = 16000
        rng = np.random.default_rng(42)
        noise = 0.01 * rng.standard_normal(sr)
        t_tone = np.linspace(0.0, 1.0, sr, endpoint=False)
        # Multi-harmonic signal mimics voiced speech bands under spectral smoothing
        speech_like = sum(
            0.12 * np.sin(2 * np.pi * freq * t_tone)
            for freq in (220.0, 330.0, 440.0, 550.0, 660.0)
        )

        # 1 s noise-only lead-in + 1 s harmonic signal with noise
        noisy = np.concatenate([noise, speech_like + noise]).astype(np.float32)

        cleaned = reduce_noise(noisy, sr=sr, stationary=True, prop_decrease=0.8)

        self.assertEqual(cleaned.dtype, np.float32)
        self.assertEqual(cleaned.shape, noisy.shape)
        self.assertTrue(np.all(np.isfinite(cleaned)))

        noise_rms_before = float(np.sqrt(np.mean(noisy[:sr] ** 2)))
        noise_rms_after = float(np.sqrt(np.mean(cleaned[:sr] ** 2)))
        sig_rms_before = float(np.sqrt(np.mean(noisy[sr:] ** 2)))
        sig_rms_after = float(np.sqrt(np.mean(cleaned[sr:] ** 2)))

        self.assertLess(noise_rms_after, noise_rms_before * 0.5)
        self.assertGreater(sig_rms_after, sig_rms_before * 0.7)
        self.assertGreater(
            sig_rms_after / noise_rms_after,
            sig_rms_before / noise_rms_before,
        )

    def test_reduce_noise_silent_and_zero_strength(self):
        sr = 16000
        silent = np.zeros(sr // 2, dtype=np.float32)
        out_silent = reduce_noise(silent, sr=sr, prop_decrease=0.8)
        self.assertTrue(np.array_equal(out_silent, silent))

        t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
        out_zero = reduce_noise(tone, sr=sr, prop_decrease=0.0)
        self.assertTrue(np.array_equal(out_zero, tone))

    def test_estimate_noise_sample_detects_gaps_and_rejects_flat_clips(self):
        sr = 16000
        rng = np.random.default_rng(1)
        noise = 0.01 * rng.standard_normal(sr)
        tone = 0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0.0, 1.0, sr, endpoint=False))
        with_gap = np.concatenate([noise, tone]).astype(np.float32)

        sample = estimate_noise_sample(with_gap, sr)
        self.assertIsNotNone(sample)
        self.assertLess(float(np.sqrt(np.mean(sample ** 2))), 0.05)

        continuous = (tone + noise).astype(np.float32)
        self.assertIsNone(estimate_noise_sample(continuous, sr))
        self.assertIsNone(estimate_noise_sample(np.zeros(sr, dtype=np.float32), sr))

    def test_reduce_noise_invalid_inputs(self):
        signal = np.zeros(1000, dtype=np.float32)

        with self.assertRaises(ValueError):
            reduce_noise(np.zeros((2, 100), dtype=np.float32), sr=16000)
        with self.assertRaises(ValueError):
            reduce_noise(np.array([], dtype=np.float32), sr=16000)
        with self.assertRaises(ValueError):
            reduce_noise(signal, sr=0)
        with self.assertRaises(ValueError):
            reduce_noise(signal, sr=16000, prop_decrease=-0.1)
        with self.assertRaises(ValueError):
            reduce_noise(signal, sr=16000, prop_decrease=1.2)
        with self.assertRaises(ValueError):
            reduce_noise(signal, sr=16000, prop_decrease=float("nan"))
        with self.assertRaises(ValueError):
            reduce_noise(np.ones(1000, dtype=np.float32), sr=16000, y_noise=np.array([], dtype=np.float32))

    def test_compute_rms_change_db(self):
        self.assertIsNone(compute_rms_change_db(0.0, 0.1))
        self.assertIsNone(compute_rms_change_db(0.1, 0.0))
        self.assertAlmostEqual(compute_rms_change_db(0.2, 0.1), -6.0206, places=3)
        self.assertAlmostEqual(compute_rms_change_db(0.1, 0.1), 0.0, places=5)

    def test_denoise_audio_file_writes_mono_pcm16_and_resamples(self):
        sr = 32000
        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False)
        noisy = 0.35 * np.sin(2 * np.pi * 440.0 * t) + 0.03 * rng.standard_normal(len(t))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "noisy_stereo.wav"
            out_wav = tmp / "nested" / "clean.wav"
            _write_pcm16_wav(src_wav, noisy, sr=sr, channels=2)

            meta = denoise_audio_file(
                src_wav,
                out_wav,
                stationary=True,
                prop_decrease=0.8,
                target_sr=16000,
            )

            self.assertTrue(out_wav.is_file())
            self.assertEqual(meta["orig_sr"], 32000)
            self.assertEqual(meta["sample_rate_hz"], 16000)
            self.assertIsNotNone(meta["rms_change_db"])

            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getsampwidth(), 2)

    def test_denoise_audio_file_invalid_params_do_not_create_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "in.wav"
            out_wav = tmp / "should_not_exist" / "clean.wav"
            _write_pcm16_wav(src_wav, np.zeros(1600, dtype=np.float32), sr=16000)

            with self.assertRaises(ValueError):
                denoise_audio_file(src_wav, out_wav, prop_decrease=2.0)
            with self.assertRaises(ValueError):
                denoise_audio_file(src_wav, out_wav, target_sr=-16000)

            self.assertFalse(out_wav.parent.exists())

    def test_compare_denoised_invalid_labels_no_dir_created(self):
        sr = 16000
        tone = 0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_wav = tmp / "raw.wav"
            clean_wav = tmp / "clean.wav"
            out_png = tmp / "never_created" / "cmp.png"
            _write_pcm16_wav(raw_wav, tone, sr=sr)
            _write_pcm16_wav(clean_wav, tone, sr=sr)

            with self.assertRaises(ValueError):
                compare_denoised(raw_wav, clean_wav, out_png, labels=("Only One",))

            self.assertFalse(out_png.parent.exists())

    def test_cli_main_creates_wav_and_plot(self):
        sr = 16000
        rng = np.random.default_rng(123)
        t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False)
        noisy = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.03 * rng.standard_normal(len(t))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_wav = tmp / "in.wav"
            out_wav = tmp / "out.wav"
            out_png = tmp / "cmp.png"
            _write_pcm16_wav(in_wav, noisy, sr=sr)

            main(
                [
                    "--in",
                    str(in_wav),
                    "--out",
                    str(out_wav),
                    "--plot",
                    str(out_png),
                ]
            )

            self.assertTrue(out_wav.is_file())
            self.assertTrue(out_png.is_file())


if __name__ == "__main__":
    unittest.main()
