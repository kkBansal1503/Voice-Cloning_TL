"""Unit tests for Voice-Cloning_TL Week 2: speaker encoder, voice cloning MVP, and similarity verification."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_io import load_wav, save_wav  # noqa: E402
from cloner import VoiceCloner, XTTSv2Backend  # noqa: E402
from speaker_encoder import compute_speaker_similarity, extract_speaker_profile  # noqa: E402
from synthetic_audio import generate_speaker_reference  # noqa: E402


class TestWeek2VoiceCloning(unittest.TestCase):
    def test_speaker_encoder_separates_low_and_high_speakers(self) -> None:
        sr = 22050
        low_sig = generate_speaker_reference("low", sr=sr)
        high_sig = generate_speaker_reference("high", sr=sr)

        low_prof = extract_speaker_profile(low_sig, sr=sr, name="low")
        high_prof = extract_speaker_profile(high_sig, sr=sr, name="high")

        self.assertEqual(low_prof.embedding.shape, (160,))
        self.assertEqual(high_prof.embedding.shape, (160,))
        self.assertLess(low_prof.median_f0_hz, 155.0)
        self.assertGreater(high_prof.median_f0_hz, 200.0)

        self_sim = compute_speaker_similarity(low_prof, low_prof)
        cross_sim = compute_speaker_similarity(low_prof, high_prof)
        self.assertAlmostEqual(self_sim, 1.0, places=4)
        self.assertLess(cross_sim, 0.98)

    def test_local_voice_cloner_transfers_pitch_and_timbre(self) -> None:
        sr = 22050
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_low = save_wav(str(tmp / "low.wav"), generate_speaker_reference("low", sr=sr), sr=sr)
            ref_high = save_wav(str(tmp / "high.wav"), generate_speaker_reference("high", sr=sr), sr=sr)

            cloner = VoiceCloner(backend="local", sr=sr)
            text = "Testing end to end voice cloning transfer"
            res_low = cloner.clone(text, str(ref_low), str(tmp / "out_low.wav"))
            res_high = cloner.clone(text, str(ref_high), str(tmp / "out_high.wav"))

            # Verify valid playable WAVs written
            sig_low, out_sr = load_wav(res_low.output_wav, target_sr=sr)
            sig_high, _ = load_wav(res_high.output_wav, target_sr=sr)
            self.assertEqual(out_sr, sr)
            self.assertGreater(len(sig_low), sr)
            self.assertGreater(len(sig_high), sr)

            # Cloned pitch tracks each speaker's vocal register
            self.assertLess(res_low.cloned_profile.median_f0_hz, 160.0)
            self.assertGreater(res_high.cloned_profile.median_f0_hz, 195.0)
            self.assertLess(res_low.pitch_error_hz, 25.0)
            self.assertLess(res_high.pitch_error_hz, 35.0)

            # Same-speaker cosine similarity exceeds cross-speaker similarity for both voices
            cross_low_to_high = compute_speaker_similarity(res_low.cloned_profile, res_high.ref_profile)
            cross_high_to_low = compute_speaker_similarity(res_high.cloned_profile, res_low.ref_profile)
            self.assertGreater(res_low.speaker_similarity, cross_low_to_high)
            self.assertGreater(res_high.speaker_similarity, cross_high_to_low)

    def test_xtts_backend_graceful_error_when_not_installed(self) -> None:
        if XTTSv2Backend.is_available():
            self.skipTest("Coqui TTS is installed in this environment")
        backend = XTTSv2Backend()
        with self.assertRaises(RuntimeError) as ctx:
            backend.synthesize("hello", "missing.wav", "out.wav")
        self.assertIn("pip install torch TTS", str(ctx.exception))

    def test_week2_cli_benchmark_exports_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "week2_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "week2_clone_demo.py"),
                    "--benchmark",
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
            self.assertIn("Week 2 Voice Cloning Benchmark", proc.stdout)
            self.assertTrue((out_dir / "cloned_speaker_low.wav").exists())
            self.assertTrue((out_dir / "cloned_speaker_high.wav").exists())
            self.assertTrue((out_dir / "week2_cloning_comparison.png").exists())

            metrics = json.loads((out_dir / "week2_metrics.json").read_text(encoding="utf-8"))
            self.assertGreater(metrics["sim_a_a"], metrics["sim_a_b"])
            self.assertGreater(metrics["sim_b_b"], metrics["sim_b_a"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
