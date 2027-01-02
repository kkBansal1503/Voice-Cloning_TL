"""Week 2: End-to-end voice cloning MVP supporting Coqui XTTS-v2 and a zero-GPU formant/prosody transfer backend."""

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from typing import List, Optional, Tuple
import numpy as np

from audio_enhance import enhance_reference_audio, loudness_normalize_and_limit
from audio_io import load_wav, peak_normalize, save_wav, trim_silence
from media_utils import DIRECT_WAV_EXTS, extract_audio_from_media
from speaker_encoder import SpeakerProfile, compute_speaker_similarity, extract_speaker_profile

DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

# Base neutral vowel formant frequencies (Hz): (F1, F2, F3)
NEUTRAL_VOWEL_FORMANTS = {
    "a": [(730.0, 95.0, 1.35), (1090.0, 130.0, 1.00), (2440.0, 210.0, 0.45)],
    "e": [(530.0, 85.0, 1.25), (1840.0, 150.0, 1.05), (2480.0, 220.0, 0.45)],
    "i": [(290.0, 75.0, 1.20), (2290.0, 175.0, 1.15), (3010.0, 240.0, 0.50)],
    "o": [(570.0, 85.0, 1.30), (840.0, 115.0, 0.95), (2410.0, 210.0, 0.40)],
    "u": [(320.0, 80.0, 1.30), (870.0, 120.0, 0.95), (2240.0, 200.0, 0.35)],
}


@dataclass
class CloneParams:
    """Week 3 tunable synthesis & preprocessing parameters."""

    speaking_rate: float = 1.0
    pitch_shift_semitones: float = 0.0
    timbre_strength: float = 0.65
    denoise_reference: bool = False
    target_rms_db: float = -18.0


@dataclass
class CloneResult:
    """Structured output and verification metrics from a voice cloning run."""

    backend_used: str
    text: str
    language: str
    reference_wav: str
    output_wav: str
    duration_sec: float
    ref_profile: SpeakerProfile
    cloned_profile: SpeakerProfile
    speaker_similarity: float
    pitch_error_hz: float


class XTTSv2Backend:
    """
    Pretrained transfer-learning backend powered by Coqui XTTS-v2
    (`tts_models/multilingual/multi-dataset/xtts_v2`).
    Requires `torch` and `TTS` (`pip install torch TTS`).
    """

    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(self) -> None:
        self._tts = None

    @staticmethod
    def is_available() -> bool:
        try:
            import TTS.api  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self):
        if self._tts is not None:
            return self._tts
        if not self.is_available():
            raise RuntimeError(
                "Coqui XTTS-v2 backend requires `torch` and `TTS`. "
                "Install with `pip install torch TTS` or run with `--backend local`."
            )
        import torch
        from TTS.api import TTS

        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        self._tts = TTS(self.MODEL_NAME).to(device)
        return self._tts

    def synthesize(
        self,
        text: str,
        reference_wav: str,
        output_wav: str,
        language: str = "en",
        sr: int = 22050,
    ) -> Tuple[np.ndarray, int]:
        tts = self._load()
        # Preprocess reference clip (trim silence + normalize) before feeding XTTS-v2
        ref_sig, ref_sr = load_wav(reference_wav, target_sr=sr)
        trimmed, _ = trim_silence(peak_normalize(ref_sig), top_db=28.0)

        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            clean_ref = save_wav(str(Path(tmpdir) / "clean_ref.wav"), trimmed, sr=ref_sr)
            tts.tts_to_file(
                text=text,
                speaker_wav=str(clean_ref),
                language=language,
                file_path=str(out_path),
            )
        return load_wav(str(out_path), target_sr=sr)


class LocalVoiceTransferBackend:
    """
    Zero-GPU, pure-NumPy Voice Transfer MVP:
      1. Extracts the reference speaker's median F0, pitch span, and smooth spectral envelope (LTAS).
      2. Maps input text to syllable/vowel tokens with natural prosody and word pauses.
      3. Synthesizes harmonic glottal speech at the reference speaker's exact F0 contour.
      4. Transfers the reference speaker's vocal-tract timbre by applying the smoothed
         Long-Term Average Spectrum (LTAS) envelope in the frequency domain.
    """

    @staticmethod
    def _text_to_syllables(text: str) -> List[Tuple[str, bool]]:
        """Convert text (including digits & punctuation) into [(vowel_key, is_word_end), ...] tokens."""
        # Expand digits into spoken words so numeric inputs synthesize cleanly
        expanded = re.sub(r"[0-9]", lambda m: f" {DIGIT_WORDS[m.group(0)]} ", text or "")
        words = re.findall(r"[A-Za-z]+", expanded.lower())
        if not words:
            return [("a", False), ("e", False), ("o", True)]

        tokens: List[Tuple[str, bool]] = []
        for word in words:
            vowels = re.findall(r"[aeiou]", word)
            if not vowels:
                vowels = ["e"]
            # Cap very long words to keep pacing natural
            vowels = vowels[:3]
            for idx, v in enumerate(vowels):
                tokens.append((v, idx == len(vowels) - 1))
        return tokens

    @staticmethod
    def _smooth_ltas(ltas: np.ndarray, kernel_size: int = 9) -> np.ndarray:
        """Smooth the speaker's LTAS to isolate the broad vocal-tract spectral envelope."""
        k = max(3, kernel_size | 1)
        kernel = np.hanning(k + 2)[1:-1]
        kernel = kernel / np.sum(kernel)
        smooth = np.convolve(ltas, kernel, mode="same").astype(np.float32)
        return smooth / max(float(np.max(smooth)), 1e-8)

    def synthesize(
        self,
        text: str,
        ref_profile: SpeakerProfile,
        output_wav: str,
        sr: int = 22050,
        params: Optional[CloneParams] = None,
    ) -> Tuple[np.ndarray, int]:
        cfg = params or CloneParams()
        rate = float(np.clip(cfg.speaking_rate, 0.65, 1.50))
        pitch_mult = float(2.0 ** (float(np.clip(cfg.pitch_shift_semitones, -6.0, 6.0)) / 12.0))
        timbre_w = float(np.clip(cfg.timbre_strength, 0.20, 0.95))

        tokens = self._text_to_syllables(text)
        f0_base = max(75.0, min(390.0, (ref_profile.median_f0_hz or 145.0) * pitch_mult))
        f0_lo, f0_hi = ref_profile.f0_range_hz
        f0_span = max(8.0, min(35.0, (f0_hi - f0_lo) * 0.5))

        # Scale vocal-tract formants smoothly relative to speaker pitch/centroid
        vocal_scale = float(np.clip(0.75 + (f0_base / 155.0) * 0.25, 0.80, 1.32))
        smooth_env = self._smooth_ltas(ref_profile.ltas_linear, kernel_size=11)
        env_freqs = np.fft.rfftfreq(2 * (len(smooth_env) - 1), d=1.0 / float(sr))

        segments: List[np.ndarray] = [np.zeros(int(0.08 * sr), dtype=np.float32)]
        total = len(tokens)

        for idx, (vowel, word_end) in enumerate(tokens):
            dur = (0.20 if word_end else 0.16) / rate
            n = max(128, int(round(dur * sr)))

            # Natural phrase prosody: slight rise early, gentle declination near sentence end
            progress = idx / max(1, total - 1)
            f0_start = f0_base + f0_span * (0.35 - 0.55 * progress)
            f0_end = f0_base + f0_span * (0.15 - 0.70 * progress)
            f0_t = np.linspace(f0_start, f0_end, n, dtype=np.float64)
            phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)

            formants = NEUTRAL_VOWEL_FORMANTS.get(vowel, NEUTRAL_VOWEL_FORMANTS["a"])
            sig = np.zeros(n, dtype=np.float64)

            for h in range(1, 30):
                f_mid = h * 0.5 * (f0_start + f0_end)
                if f_mid >= sr / 2.0 - 200.0:
                    break
                # Blend vowel formant resonance with the reference speaker's measured LTAS envelope
                vowel_gain = 0.10
                for fc, bw, g in formants:
                    fc_scaled = fc * vocal_scale
                    vowel_gain += g * np.exp(-0.5 * ((f_mid - fc_scaled) / bw) ** 2)

                ltas_gain = float(np.interp(f_mid, env_freqs, smooth_env))
                amp = (1.0 / (h ** 0.75)) * ((1.0 - timbre_w) * vowel_gain + timbre_w * (0.15 + 1.8 * ltas_gain))
                sig += amp * np.sin(h * phase)

            # Smooth syllable attack/release envelope
            fade = max(1, min(n // 4, int(0.025 * sr / rate)))
            win = np.ones(n, dtype=np.float64)
            win[:fade] = np.linspace(0.0, 1.0, fade)
            win[-fade:] = np.linspace(1.0, 0.0, fade)
            segments.append((sig * win).astype(np.float32))

            gap_sec = (0.075 if word_end else 0.025) / rate
            segments.append(np.zeros(max(16, int(gap_sec * sr)), dtype=np.float32))

        segments.append(np.zeros(int(0.08 * sr), dtype=np.float32))
        combined = np.concatenate(segments)

        # Global spectral-envelope refinement so overall timbre closely tracks ref_profile.ltas_linear
        spec = np.fft.rfft(combined)
        freqs = np.fft.rfftfreq(len(combined), d=1.0 / float(sr))
        target_env = np.interp(freqs, env_freqs, smooth_env)
        curr_mag = np.abs(spec)
        k_smooth = max(5, (len(curr_mag) // 80) | 1)
        curr_env = np.convolve(curr_mag, np.ones(k_smooth) / k_smooth, mode="same")
        curr_env = curr_env / max(float(np.max(curr_env)), 1e-8)

        # Bounded transfer ratio blended by timbre_strength prevents noise amplification
        raw_transfer = np.clip((target_env + 0.05) / (curr_env + 0.05), 0.35, 2.8)
        transfer = (1.0 - timbre_w) + timbre_w * raw_transfer
        shaped = np.fft.irfft(spec * transfer, n=len(combined)).astype(np.float32)

        final_sig = loudness_normalize_and_limit(shaped, target_rms_db=cfg.target_rms_db, peak_ceiling=0.94)
        save_wav(output_wav, final_sig, sr=sr)
        return final_sig, sr


class VoiceCloner:
    """Unified Week 2 voice cloning pipeline with `auto`, `xtts`, and `local` backends."""

    def __init__(self, backend: str = "auto", language: str = "en", sr: int = 22050) -> None:
        if backend not in ("auto", "xtts", "local"):
            raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'xtts', or 'local'.")
        self.requested_backend = backend
        self.language = language
        self.sr = sr
        self._xtts = XTTSv2Backend()
        self._local = LocalVoiceTransferBackend()

    def active_backend_name(self) -> str:
        if self.requested_backend == "xtts":
            return "xtts-v2"
        if self.requested_backend == "auto" and self._xtts.is_available():
            return "xtts-v2"
        return "local-formant-transfer"

    def clone(
        self,
        text: str,
        reference_wav: str,
        output_wav: str,
        speaker_name: Optional[str] = None,
        params: Optional[CloneParams] = None,
    ) -> CloneResult:
        """Clone a speaker's voice from any WAV/MP3/MP4 reference clip and synthesize `text`."""
        cfg = params or CloneParams()
        ref_path = Path(reference_wav)

        with tempfile.TemporaryDirectory() as tmpdir:
            working_ref = reference_wav
            if ref_path.suffix.lower() not in DIRECT_WAV_EXTS:
                working_ref = str(
                    extract_audio_from_media(
                        str(ref_path),
                        str(Path(tmpdir) / "extracted_ref.wav"),
                        sr=self.sr,
                    )
                )

            ref_sig, ref_sr = load_wav(working_ref, target_sr=self.sr)
            if cfg.denoise_reference:
                ref_sig = enhance_reference_audio(ref_sig, sr=ref_sr, denoise=True, target_rms_db=cfg.target_rms_db)

            name = speaker_name or ref_path.stem
            ref_profile = extract_speaker_profile(ref_sig, sr=ref_sr, name=name)

            backend_name = self.active_backend_name()
            if backend_name == "xtts-v2":
                ref_for_xtts = working_ref
                if cfg.denoise_reference:
                    ref_for_xtts = str(save_wav(str(Path(tmpdir) / "denoised_ref.wav"), ref_sig, sr=ref_sr))
                cloned_sig, out_sr = self._xtts.synthesize(
                    text=text,
                    reference_wav=ref_for_xtts,
                    output_wav=output_wav,
                    language=self.language,
                    sr=self.sr,
                )
            else:
                cloned_sig, out_sr = self._local.synthesize(
                    text=text,
                    ref_profile=ref_profile,
                    output_wav=output_wav,
                    sr=self.sr,
                    params=cfg,
                )

        cloned_profile = extract_speaker_profile(cloned_sig, sr=out_sr, name=f"cloned_{name}")
        similarity = compute_speaker_similarity(ref_profile, cloned_profile)
        pitch_err = abs(ref_profile.median_f0_hz - cloned_profile.median_f0_hz)

        return CloneResult(
            backend_used=backend_name,
            text=text,
            language=self.language,
            reference_wav=str(reference_wav),
            output_wav=str(output_wav),
            duration_sec=len(cloned_sig) / float(out_sr),
            ref_profile=ref_profile,
            cloned_profile=cloned_profile,
            speaker_similarity=similarity,
            pitch_error_hz=pitch_err,
        )
