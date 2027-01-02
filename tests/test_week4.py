"""Unit tests for Voice-Cloning_TL Week 4: cross-voice eval, digit/media handling, demo video, Colab notebook & CLI."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_io import save_wav  # noqa: E402
from cloner import LocalVoiceTransferBackend  # noqa: E402
from eval_suite import run_week4_evaluation  # noqa: E402
from media_utils import extract_audio_from_media  # noqa: E402
from record_voice_demo import record_voice_demo  # noqa: E402
from synthetic_audio import generate_speaker_reference  # noqa: E402


class TestWeek4PolishAndDemo(unittest.TestCase):
    def test_digit_and_punctuation_text_expansion(self) -> None:
        tokens_num = LocalVoiceTransferBackend._text_to_syllables("2026!")
        self.assertGreaterEqual(len(tokens_num), 4)
        tokens_empty = LocalVoiceTransferBackend._text_to_syllables("...")
        self.assertGreaterEqual(len(tokens_empty), 1)

    def test_media_utils_wav_trim_and_resample(self) -> None:
        sr = 22050
        sig = generate_speaker_reference("mid", sr=sr)
        with tempfile.TemporaryDirectory() as tmpdir:
            src_wav = save_wav(str(Path(tmpdir) / "in.wav"), sig, sr=sr)
            out_wav = extract_audio_from_media(
                str(src_wav),
                str(Path(tmpdir) / "clipped.wav"),
                start_sec=0.2,
                duration_sec=1.0,
                sr=16000,
            )
            self.assertTrue(out_wav.exists() and out_wav.stat().st_size > 10_000)

    def test_cross_voice_and_multi_input_evaluation_passes_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report, png_path, json_path = run_week4_evaluation(output_dir=tmpdir, backend="local")
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 20_000)
            self.assertTrue(json_path.exists())
            self.assertEqual(report["voice_passes"], 4)
            self.assertEqual(report["input_passes"], 4)
            self.assertEqual(report["total_cases"], 8)

    def test_record_demo_video_and_colab_notebook_valid(self) -> None:
        # Ensure Week 4 evaluation dashboard exists before recording showcase
        eval_png = REPO_ROOT / "outputs" / "week4" / "week4_cross_voice_evaluation.png"
        if not eval_png.exists():
            run_week4_evaluation(output_dir=str(REPO_ROOT / "outputs" / "week4"), backend="local")

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path, preview_path, n_frames = record_voice_demo(
                repo_root=str(REPO_ROOT),
                output_dir=tmpdir,
                fps=12,
            )
            self.assertTrue(video_path.exists() and video_path.stat().st_size > 40_000)
            self.assertTrue(preview_path.exists() and preview_path.stat().st_size > 20_000)
            self.assertGreater(n_frames, 80)

            cap = cv2.VideoCapture(str(video_path))
            self.assertTrue(cap.isOpened())
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok and frame is not None)
            self.assertEqual(frame.shape, (720, 1280, 3))

        nb_path = REPO_ROOT / "notebooks" / "Voice_Cloning_Colab_Demo.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 3)

    def test_unified_cli_and_pyproject_present(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SRC_DIR / "main.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Available commands:", proc.stdout)
        self.assertIn("eval", proc.stdout)
        self.assertIn("record-demo", proc.stdout)
        self.assertTrue((REPO_ROOT / "pyproject.toml").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
