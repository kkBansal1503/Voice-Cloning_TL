"""Zero-shot voice cloning pipeline built around Coqui XTTS-v2."""

import os
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
SUPPORTED_LANGUAGES = ["en", "hi", "es", "fr", "de", "it", "pt", "ja", "zh-cn"]

MIN_REF_DURATION_S = 1.5
SILENCE_RMS_THRESHOLD = 1e-4
SILENCE_PEAK_THRESHOLD = 1e-3


def validate_text(text):
    """Strip whitespace and reject empty prompts with a clear message."""
    if text is None:
        raise ValueError("Please enter some text to synthesize.")
    cleaned = str(text).strip()
    if not cleaned:
        raise ValueError("Please enter some text to synthesize.")
    return cleaned


def _audio_levels(audio):
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    return rms, peak


def prepare_reference_audio(wav_path, out_dir, apply_denoise=False, sample_rate=22050):
    """Load, validate, optionally denoise, and save a clean mono reference WAV."""
    if not wav_path:
        raise ValueError("Please upload or record a reference voice clip (5-10 seconds recommended).")

    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Reference audio file was not found: {wav_path}. Please upload or record a clip again."
        )

    try:
        audio, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    except Exception as exc:
        raise ValueError(
            "Could not read the audio file. Please upload a valid WAV or MP3 clip."
        ) from exc

    if audio.size == 0:
        raise ValueError("The reference audio file is empty. Please provide a 5-10 second clip.")

    duration = len(audio) / sr
    rms, peak = _audio_levels(audio)

    if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
        raise ValueError(
            "The reference audio appears silent or too quiet to clone. "
            "Please record closer to the mic or upload a clearer clip."
        )

    if duration < MIN_REF_DURATION_S:
        raise ValueError(
            f"Reference clip is too short ({duration:.1f}s). "
            f"Please provide at least {MIN_REF_DURATION_S:.1f}s of clear speech (5-10s works best)."
        )

    if apply_denoise:
        audio = nr.reduce_noise(y=audio, sr=sr, stationary=True).astype(np.float32)
        rms, peak = _audio_levels(audio)
        if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
            raise ValueError(
                "Denoising removed almost all sound from the clip. "
                "Try turning noise cleanup off or using a clearer recording."
            )

    if peak > 0.99:
        audio = audio * (0.95 / peak)
        rms, peak = _audio_levels(audio)

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = "ref_denoised.wav" if apply_denoise else "ref_raw.wav"
    saved_path = target_dir / filename
    sf.write(saved_path, audio.astype(np.float32), int(sr), subtype="PCM_16")

    stats = {
        "duration_s": round(duration, 2),
        "sr": int(sr),
        "rms": round(rms, 5),
        "peak": round(peak, 4),
        "denoised": bool(apply_denoise),
    }
    return str(saved_path), stats


class VoiceCloner:
    """Lazy-loading wrapper around Coqui XTTS-v2 for local GPU or CPU inference."""

    def __init__(self, model_name=XTTS_MODEL_NAME):
        self.model_name = model_name
        self.tts = None
        self.device = None

    def _load_model(self):
        if self.tts is not None:
            return

        # XTTS-v2 is distributed under the Coqui Public Model License (CPML, non-commercial).
        # Setting this avoids hanging on an interactive stdin prompt inside Gradio.
        os.environ.setdefault("COQUI_TOS_AGREED", "1")

        try:
            import torch
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError(
                "Voice cloning dependencies are missing. Run: pip install coqui-tts torch torchaudio"
            ) from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # PyTorch 2.6+ defaults torch.load(weights_only=True), which blocks XTTS config objects.
        original_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        try:
            torch.load = _compat_load
            self.tts = TTS(self.model_name).to(self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {self.model_name} on {self.device}. "
                f"Check your internet connection (first run downloads model weights) "
                f"or GPU memory. Details: {exc}"
            ) from exc
        finally:
            torch.load = original_load

    def synthesize(self, text, reference_wav, out_dir, language="en", apply_denoise=False):
        """Clone the speaker from reference_wav and save generated speech as a WAV."""
        clean_text = validate_text(text)
        if language not in SUPPORTED_LANGUAGES:
            supported = ", ".join(SUPPORTED_LANGUAGES)
            raise ValueError(f"Unsupported language '{language}'. Choose one of: {supported}.")

        prepared_ref, ref_stats = prepare_reference_audio(
            reference_wav,
            out_dir=out_dir,
            apply_denoise=apply_denoise,
        )

        self._load_model()

        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        gen_path = target_dir / "generated.wav"

        try:
            self.tts.tts_to_file(
                text=clean_text,
                speaker_wav=prepared_ref,
                language=language,
                file_path=str(gen_path),
            )
        except RuntimeError as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                raise RuntimeError(
                    "GPU ran out of memory while synthesizing speech. "
                    "Try a shorter sentence or close other GPU applications."
                ) from exc
            raise RuntimeError(f"Speech synthesis failed: {message}") from exc
        except Exception as exc:
            raise RuntimeError(f"Speech synthesis failed: {exc}") from exc

        if not gen_path.is_file():
            raise RuntimeError("The model finished without creating an output audio file.")

        gen_audio, gen_sr = librosa.load(str(gen_path), sr=None, mono=True)
        gen_rms, gen_peak = _audio_levels(gen_audio)
        if gen_audio.size == 0 or gen_rms < SILENCE_RMS_THRESHOLD or gen_peak < SILENCE_PEAK_THRESHOLD:
            raise RuntimeError(
                "Generated audio came out empty or silent. Try a clearer 5-10s reference clip."
            )

        return {
            "generated_wav": str(gen_path),
            "reference_wav": prepared_ref,
            "device": self.device,
            "model_name": self.model_name,
            "ref_stats": ref_stats,
            "gen_duration_s": round(len(gen_audio) / gen_sr, 2),
            "denoised": bool(apply_denoise),
        }

