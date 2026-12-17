"""Reusable audio preprocessing utilities."""
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf


def preprocess(path, target_sr=22050, top_db=30, normalize=True, output_path=None):
    """Load audio, convert to mono, resample, trim edges, peak-normalize and optionally save.

    Args:
        path: Input audio file path.
        target_sr: Desired sampling rate in Hz.
        top_db: Silence-trimming threshold relative to the reference level.
        normalize: Apply peak normalization when True.
        output_path: Optional destination WAV path.

    Returns:
        (audio, sr): Processed mono float32 samples and sampling rate.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if target_sr <= 0:
        raise ValueError("target_sr must be positive.")

    audio, sr = librosa.load(path, sr=None, mono=False)

    if audio.ndim > 1:
        audio = librosa.to_mono(audio)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    audio, _ = librosa.effects.trim(audio, top_db=top_db)

    if normalize and np.any(audio):
        audio = librosa.util.normalize(audio)

    audio = audio.astype(np.float32)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, audio, sr, format="WAV")

    return audio, sr
