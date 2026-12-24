"""Audio loading, validation, resampling, and normalization utilities.

DSP note:
    Digital audio stores air-pressure amplitude as a 1D array of samples
    (usually float32 in [-1.0, 1.0]) recorded at ``sample_rate`` Hz.
    By the Nyquist theorem, a signal sampled at ``sr`` Hz can accurately
    represent frequencies only up to ``sr / 2`` Hz (12 kHz for 24 kHz audio).
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

DEFAULT_SAMPLE_RATE = 24_000


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Collapse a multi-channel waveform to a contiguous 1D float32 mono array."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr)
    if arr.ndim == 2:
        # soundfile returns (samples, channels); librosa returns (channels, samples).
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            mono = arr.mean(axis=0)
        else:
            mono = arr.mean(axis=1)
        return np.ascontiguousarray(mono, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono waveform from ``orig_sr`` to ``target_sr`` Hz."""
    mono = to_mono(waveform)
    if orig_sr == target_sr:
        return mono
    resampled = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def load_audio(
    path: str | Path,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 samples plus its sampling rate.

    Tries ``soundfile`` first (fast, lossless WAV/FLAC/OGG without extra codecs)
    and falls back to ``librosa.load`` for compressed formats like MP3/M4A.
    """
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        samples = to_mono(data) if mono else np.asarray(data, dtype=np.float32)
        if target_sr is not None and sr != target_sr:
            if not mono and samples.ndim > 1:
                raise ValueError("Resampling with mono=False is not supported yet.")
            samples = resample_audio(samples, orig_sr=int(sr), target_sr=int(target_sr))
            sr = int(target_sr)
        return samples, int(sr)
    except (sf.LibsndfileError, OSError, RuntimeError) as sf_exc:
        try:
            samples, sr = librosa.load(str(audio_path), sr=target_sr, mono=mono)
            return np.ascontiguousarray(samples, dtype=np.float32), int(sr)
        except Exception as lr_exc:
            raise RuntimeError(
                f"Failed to load '{audio_path}'. soundfile error: {sf_exc}; librosa error: {lr_exc}"
            ) from lr_exc


def save_wav(path: str | Path, waveform: np.ndarray, sample_rate: int) -> Path:
    """Write a float32 waveform to a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(to_mono(waveform), -1.0, 1.0)
    sf.write(str(out_path), clipped, int(sample_rate), subtype="PCM_16")
    return out_path


def peak_normalize(waveform: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale waveform so its maximum absolute amplitude equals ``target_peak``."""
    mono = to_mono(waveform)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak == 0.0:
        return mono
    return np.ascontiguousarray(mono * (target_peak / peak), dtype=np.float32)


def trim_silence(waveform: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    """Trim leading and trailing silence below ``top_db`` relative to the clip peak."""
    mono = to_mono(waveform)
    if mono.size == 0:
        return mono
    trimmed, _ = librosa.effects.trim(mono, top_db=top_db)
    return np.ascontiguousarray(trimmed, dtype=np.float32)
