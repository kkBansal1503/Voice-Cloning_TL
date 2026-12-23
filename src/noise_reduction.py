"""Input audio noise cleaning using spectral gating (noisereduce)."""

from __future__ import annotations

from pathlib import Path

import noisereduce as nr
import numpy as np

from src.audio_preprocess import DEFAULT_SAMPLE_RATE, load_audio, normalize_audio
from src.audio_utils import save_audio

DEFAULT_OUTPUT_DIR = Path("outputs")


def reduce_noise_waveform(
    audio: np.ndarray,
    sr: int,
    prop_decrease: float = 0.8,
    stationary: bool = True,
) -> np.ndarray:
    """Apply spectral noise reduction to a 1D waveform and peak-normalize the result."""
    if audio.size == 0:
        raise ValueError("Cannot reduce noise on an empty audio signal.")
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")
    if not 0.0 <= prop_decrease <= 1.0:
        raise ValueError(f"prop_decrease must be in [0.0, 1.0], got {prop_decrease}.")

    if prop_decrease == 0.0:
        return normalize_audio(audio)

    cleaned = nr.reduce_noise(
        y=audio.astype(np.float32),
        sr=sr,
        prop_decrease=prop_decrease,
        stationary=stationary,
    )
    return normalize_audio(np.asarray(cleaned, dtype=np.float32))


def denoise_audio_file(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    prop_decrease: float = 0.8,
    stationary: bool = True,
) -> Path:
    """Denoise ``audio_path`` into a new .wav file while preserving the original clip."""
    src_path = Path(audio_path)
    audio, sr = load_audio(src_path, target_sr=target_sr, mono=True, normalize=True)
    cleaned = reduce_noise_waveform(
        audio,
        sr=sr,
        prop_decrease=prop_decrease,
        stationary=stationary,
    )

    if output_path is None:
        out_path = DEFAULT_OUTPUT_DIR / f"{src_path.stem}_denoised.wav"
    else:
        out_path = Path(output_path)

    return save_audio(cleaned, sr, out_path)
