"""Zero-shot voice cloning inference wrapper (Coqui XTTS-v2)."""

from __future__ import annotations

import argparse
from datetime import datetime
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from src.audio_utils import prepare_reference_wav, validate_reference_audio

DEFAULT_XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_OUTPUT_DIR = Path("outputs")


@dataclass(frozen=True)
class CloningResult:
    """Metadata and output location for a synthesized voice cloning clip."""

    output_path: Path
    model_name: str
    language: str
    device: str
    duration_sec: float
    inference_time_sec: float
    reference_audio: Path
    text: str


def _detect_device(requested_device: str | None = None) -> str:
    if requested_device:
        return requested_device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class VoiceCloner:
    """Reusable wrapper around Coqui XTTS-v2 for zero-shot voice cloning."""

    def __init__(
        self,
        model_name: str = DEFAULT_XTTS_MODEL,
        device: str | None = None,
        tts_engine: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = _detect_device(device)
        self._tts = tts_engine

    def _get_engine(self) -> Any:
        if self._tts is not None:
            return self._tts

        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError(
                "Coqui TTS is not installed in this environment. "
                "Install it in Colab or your GPU environment with: pip install coqui-tts"
            ) from exc

        self._tts = TTS(self.model_name).to(self.device)
        return self._tts

    def clone_voice(
        self,
        reference_audio: str | Path,
        text: str,
        output_path: str | Path | None = None,
        language: str = "en",
        min_ref_duration: float = 3.0,
        max_ref_duration: float = 30.0,
        preprocess_reference: bool = True,
    ) -> CloningResult:
        """Clone the speaker from ``reference_audio`` speaking ``text``."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Target text must not be empty.")

        validation = validate_reference_audio(
            reference_audio,
            min_duration_sec=min_ref_duration,
            max_duration_sec=max_ref_duration,
        )
        if not validation.valid:
            raise ValueError(validation.message)

        ref_path = validation.path
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = DEFAULT_OUTPUT_DIR / f"cloned_{ref_path.stem}_{timestamp}.wav"
        else:
            out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        speaker_wav = ref_path
        if preprocess_reference:
            prepared_path = out_path.parent / f"{ref_path.stem}_prepared_ref.wav"
            speaker_wav = prepare_reference_wav(ref_path, output_path=prepared_path)

        engine = self._get_engine()
        start = time.perf_counter()
        engine.tts_to_file(
            text=cleaned_text,
            speaker_wav=str(speaker_wav),
            language=language,
            file_path=str(out_path),
        )
        elapsed = time.perf_counter() - start

        if not out_path.is_file():
            raise RuntimeError(f"Voice cloning did not produce output file: {out_path}")

        info = sf.info(str(out_path))
        return CloningResult(
            output_path=out_path,
            model_name=self.model_name,
            language=language,
            device=self.device,
            duration_sec=round(float(info.duration), 3),
            inference_time_sec=round(elapsed, 3),
            reference_audio=ref_path,
            text=cleaned_text,
        )


def clone_voice(
    reference_audio: str | Path,
    text: str,
    output_path: str | Path | None = None,
    language: str = "en",
    model_name: str = DEFAULT_XTTS_MODEL,
    device: str | None = None,
) -> CloningResult:
    """Convenience function to run one-off zero-shot voice cloning."""
    cloner = VoiceCloner(model_name=model_name, device=device)
    return cloner.clone_voice(
        reference_audio=reference_audio,
        text=text,
        output_path=output_path,
        language=language,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate cloned speech from a 5-10s consented reference audio clip."
    )
    parser.add_argument("--ref", type=Path, required=True, help="Path to reference voice clip.")
    parser.add_argument("--text", type=str, required=True, help="Text for the cloned voice to speak.")
    parser.add_argument("--language", type=str, default="en", help="Language code (default: en).")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .wav path (defaults to outputs/cloned_<name>_<timestamp>.wav).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu').")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = clone_voice(
        reference_audio=args.ref,
        text=args.text,
        output_path=args.output,
        language=args.language,
        device=args.device,
    )
    print(
        f"Generated {result.output_path} ({result.duration_sec}s audio) "
        f"in {result.inference_time_sec}s on {result.device}."
    )


if __name__ == "__main__":
    main()
