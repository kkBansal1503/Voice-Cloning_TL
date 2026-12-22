"""Extract FFT, log Mel power, pitch and audio statistics."""

import librosa
import numpy as np

from preprocessing import N_FFT

HOP_LENGTH = 512
N_MELS = 128
FMAX = 8000


def compute_fft(y: np.ndarray, sr: int):
    """Single-sided amplitude spectrum in dB relative to full scale."""
    n = len(y)
    window = np.hanning(n)
    fft_vals = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    # Correct Hann-window coherent gain and double non-edge bins.
    mag = np.abs(fft_vals) / np.sum(window)
    if n % 2 == 0:
        mag[1:-1] *= 2
    else:
        mag[1:] *= 2

    mag_db = 20 * np.log10(np.maximum(mag, 1e-10))
    return freqs, mag_db


def compute_mel_spectrogram(y: np.ndarray, sr: int):
    """Log Mel power, relative to the peak within this recording."""
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmax=min(FMAX, sr / 2)
    )
    return librosa.power_to_db(mel_spec, ref=np.max, top_db=80)


def compute_pitch(y: np.ndarray, sr: int):
    """Estimate F0; unvoiced frames remain NaN."""
    f0, voiced, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr,
        frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    f0 = np.where(voiced, f0, np.nan)
    times = librosa.times_like(f0, sr=sr, hop_length=HOP_LENGTH)
    return times, f0


def compute_statistics(y: np.ndarray, sr: int, f0: np.ndarray):
    """Return simple descriptive metrics; not a voice-identity score."""
    valid_f0 = f0[np.isfinite(f0)]
    return {
        "duration": len(y) / sr,
        "rms": float(np.sqrt(np.mean(y ** 2))),
        "mean_f0": float(np.mean(valid_f0)) if valid_f0.size else None,
        "centroid": float(np.mean(
            librosa.feature.spectral_centroid(
                y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
            )
        )),
    }
