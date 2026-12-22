"""Load, validate, resample and trim recordings."""

from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16000
N_FFT = 2048


def load_audio(file_path: str, target_sr: int = SAMPLE_RATE):
    """Load mono audio, resample, and trim leading/trailing silence."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    y, sr = librosa.load(path, sr=target_sr, mono=True)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("Audio is empty or contains invalid samples.")
    if np.max(np.abs(y)) < 1e-7:
        raise ValueError("Audio is effectively silent.")

    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < N_FFT:
        raise ValueError(
            f"Audio after trimming is too short; need at least "
            f"{N_FFT / sr:.3f} seconds."
        )
    return y, sr
