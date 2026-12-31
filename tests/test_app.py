import tempfile
import unittest
import wave
from pathlib import Path

import gradio as gr
import numpy as np

from src.app import (
    build_app,
    process_compare_tab,
    process_denoise_tab,
    process_inspect_tab,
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


class TestApp(unittest.TestCase):
    def test_build_app_returns_gradio_blocks(self):
        demo = build_app()
        self.assertIsInstance(demo, gr.Blocks)

    def test_process_denoise_tab_basic_and_xtts_prep(self):
        sr = 16000
        rng = np.random.default_rng(7)
        noise = 0.01 * rng.standard_normal(sr // 2)
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False)
        tone = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (220.0, 440.0, 660.0))
        raw = np.concatenate([noise, tone + noise]).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "noisy.wav"
            out_dir = tmp / "studio"
            _write_pcm16_wav(src_wav, raw, sr=sr)

            clean_wav, plot_png, summary = process_denoise_tab(
                str(src_wav),
                prop_decrease=0.8,
                stationary=True,
                prepare_for_xtts=True,
                output_dir=out_dir,
            )

            self.assertTrue(Path(clean_wav).is_file())
            self.assertTrue(Path(plot_png).is_file())
            self.assertIn("XTTS-v2 Prep:   22,050 Hz mono", summary)
            self.assertIn("RMS Change:", summary)

            with wave.open(clean_wav, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 22050)

    def test_process_compare_tab_and_default_labels(self):
        sr_a, sr_b = 16000, 24000
        t_a = np.linspace(0.0, 0.3, int(sr_a * 0.3), endpoint=False)
        t_b = np.linspace(0.0, 0.6, int(sr_b * 0.6), endpoint=False)
        sig_a = 0.3 * np.sin(2 * np.pi * 440.0 * t_a)
        sig_b = 0.3 * np.sin(2 * np.pi * 440.0 * t_b)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav_a = tmp / "ref.wav"
            wav_b = tmp / "clone.wav"
            out_dir = tmp / "studio"
            _write_pcm16_wav(wav_a, sig_a, sr=sr_a)
            _write_pcm16_wav(wav_b, sig_b, sr=sr_b)

            plot_png, summary = process_compare_tab(
                str(wav_a),
                str(wav_b),
                ref_label="   ",
                clone_label="",
                output_dir=out_dir,
            )

            self.assertTrue(Path(plot_png).is_file())
            self.assertIn("Reference Voice:", summary)
            self.assertIn("Cloned Voice:", summary)
            self.assertIn("Duration Ratio (B / A): 2.00x", summary)

    def test_process_inspect_tab(self):
        sr = 16000
        t = np.linspace(0.0, 0.4, int(sr * 0.4), endpoint=False)
        sig = 0.3 * np.sin(2 * np.pi * 500.0 * t)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "sample.wav"
            out_dir = tmp / "studio"
            _write_pcm16_wav(src_wav, sig, sr=sr)

            wave_png, stft_png, mel_png, summary = process_inspect_tab(
                str(src_wav),
                n_fft=512,
                output_dir=out_dir,
            )

            self.assertTrue(Path(wave_png).is_file())
            self.assertTrue(Path(stft_png).is_file())
            self.assertTrue(Path(mel_png).is_file())
            self.assertIn("STFT Shape / Spacing:", summary)
            self.assertIn("31.25 Hz per bin", summary)

    def test_missing_or_invalid_inputs_raise_gradio_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "sample.wav"
            out_dir = tmp / "studio"
            _write_pcm16_wav(src_wav, np.zeros(1600, dtype=np.float32), sr=16000)

            with self.assertRaises(gr.Error):
                process_denoise_tab(None, output_dir=out_dir)
            with self.assertRaises(gr.Error):
                process_denoise_tab(str(tmp / "missing.wav"), output_dir=out_dir)
            with self.assertRaises(gr.Error):
                process_denoise_tab(str(src_wav), prop_decrease=1.5, output_dir=out_dir)
            with self.assertRaises(gr.Error):
                process_compare_tab(str(src_wav), None, output_dir=out_dir)
            with self.assertRaises(gr.Error):
                process_inspect_tab(str(src_wav), n_fft=0, output_dir=out_dir)


if __name__ == "__main__":
    unittest.main()
