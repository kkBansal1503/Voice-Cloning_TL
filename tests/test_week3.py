"""Unit tests for Voice-Cloning_TL Week 3: denoising enhancement, parameter tuning, 3x3 matrix & Streamlit UI."""

import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_enhance import (  # noqa: E402
    compute_snr_against_clean,
    enhance_reference_audio,
    evaluate_audio_quality,
)
from audio_io import save_wav  # noqa: E402
from cloner import CloneParams, VoiceCloner  # noqa: E402
from synthetic_audio import add_realistic_room_noise, generate_speaker_reference  # noqa: E402


class TestWeek3QualityAndStudio(unittest.TestCase):
    def test_denoising_improves_snr_and_limits_loudness(self) -> None:
        sr = 22050
        clean = generate_speaker_reference("low", sr=sr)
        noisy = add_realistic_room_noise(clean, sr=sr, target_snr_db=8.0, seed=77)
        enhanced = enhance_reference_audio(noisy, sr=sr, denoise=True, highpass_hz=75.0, target_rms_db=-18.0)

        snr_before = compute_snr_against_clean(clean, noisy)
        snr_after = compute_snr_against_clean(clean, enhanced)
        self.assertGreater(snr_after, snr_before + 3.0)

        qual = evaluate_audio_quality(enhanced, sr=sr)
        self.assertLessEqual(float(np.max(np.abs(enhanced))), 0.96)
        self.assertGreater(qual.rms_dbfs, -26.0)

    def test_speaking_rate_and_pitch_shift_tuning(self) -> None:
        sr = 22050
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref = save_wav(str(tmp / "mid.wav"), generate_speaker_reference("mid", sr=sr), sr=sr)
            cloner = VoiceCloner(backend="local", sr=sr)
            text = "Tuning speaking rate and pitch control"

            slow = cloner.clone(text, str(ref), str(tmp / "slow.wav"), params=CloneParams(speaking_rate=0.80))
            fast = cloner.clone(text, str(ref), str(tmp / "fast.wav"), params=CloneParams(speaking_rate=1.25))
            self.assertGreater(slow.duration_sec, fast.duration_sec * 1.35)

            p_down = cloner.clone(text, str(ref), str(tmp / "pdown.wav"), params=CloneParams(pitch_shift_semitones=-2.5))
            p_up = cloner.clone(text, str(ref), str(tmp / "pup.wav"), params=CloneParams(pitch_shift_semitones=+2.5))
            self.assertGreater(p_up.cloned_profile.median_f0_hz, p_down.cloned_profile.median_f0_hz + 25.0)

    def test_week3_benchmark_cli_and_3x3_diagonal_dominance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "week3_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week3_studio_demo.py"),
                    "--benchmark-week3",
                    "--backend",
                    "local",
                    "--save-output",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(REPO_ROOT),
            )
            self.assertIn("3x3 Top-1 Matches : 3/3", proc.stdout)
            self.assertTrue((out_dir / "week3_denoising_enhancement.png").exists())
            self.assertTrue((out_dir / "week3_multispeaker_matrix.png").exists())
            self.assertTrue((out_dir / "week3_metrics.json").exists())

            data = json.loads((out_dir / "week3_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(data["diag_hits"], 3)
            self.assertGreater(data["snr_gain_db"], 3.0)

    def test_streamlit_studio_compiles_cleanly(self) -> None:
        py_compile.compile(str(SRC_DIR / "app_streamlit.py"), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
