"""Audio I/O and basic preprocessing utilities (WAV read/write, resample, normalize, silence trim)."""

from pathlib import Path
from typing import Tuple
import wave
import numpy as np


def load_wav(path: str, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Load a PCM WAV file into a mono float32 array in [-1.0, 1.0].
    Resamples linearly to `target_sr` when `target_sr > 0` and sample rates differ.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    with wave.open(str(file_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if target_sr > 0 and sr != target_sr:
        data = resample_linear(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return data.astype(np.float32), sr


def save_wav(path: str, signal: np.ndarray, sr: int = 22050) -> Path:
    """Save a mono float array in [-1.0, 1.0] as a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(signal, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    return out_path


def resample_linear(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1D signal from `orig_sr` to `target_sr` using linear interpolation."""
    if orig_sr == target_sr or len(signal) == 0:
        return signal.astype(np.float32)
    duration = len(signal) / float(orig_sr)
    target_len = max(1, int(round(duration * target_sr)))
    orig_x = np.linspace(0.0, duration, num=len(signal), endpoint=False)
    target_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(target_x, orig_x, signal).astype(np.float32)


def peak_normalize(signal: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale waveform amplitude so its peak equals `target_peak`."""
    if len(signal) == 0:
        return signal.astype(np.float32)
    peak = float(np.max(np.abs(signal)))
    if peak < 1e-9:
        return signal.astype(np.float32)
    return (signal * (target_peak / peak)).astype(np.float32)


def trim_silence(
    signal: np.ndarray,
    top_db: float = 30.0,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Trim leading and trailing silence whose frame RMS energy is more than `top_db`
    below the peak frame energy. Returns (trimmed_signal, (start_idx, end_idx)).
    """
    n = len(signal)
    if n < frame_length:
        return signal.copy(), (0, n)

    n_frames = 1 + (n - frame_length) // hop_length
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = signal[i * hop_length : i * hop_length + frame_length]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    ref = float(np.max(rms))
    if ref < 1e-9:
        return signal.copy(), (0, n)

    db = 20.0 * np.log10(np.maximum(rms, 1e-12) / ref)
    active = np.where(db > -abs(top_db))[0]
    if len(active) == 0:
        return signal.copy(), (0, n)

    start_idx = int(active[0] * hop_length)
    end_idx = int(min(n, active[-1] * hop_length + frame_length))
    return signal[start_idx:end_idx].copy(), (start_idx, end_idx)
