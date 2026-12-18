"""Signal analysis used across the project: FFT spectrum, Mel-spectrogram, pitch, voice features.
(Started as the Week 1 analyzer; week1/analyze.py is now the plotting command-line tool.)
"""
import librosa
import numpy as np

SR = 16000      # CMU ARCTIC sample rate; every clip is loaded at this rate
N_FFT = 1024    # FFT window: 64 ms at 16 kHz
HOP = 256       # step between windows: 16 ms
N_MELS = 80     # Mel bands, the same count most TTS models use
FMIN, FMAX = 60, 400  # pitch search range in Hz, covers male and female speech


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def fft_spectrum(y):
    """Magnitude of the FFT of the whole clip, in dB, with its frequency axis."""
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), d=1 / SR)
    return freqs, 20 * np.log10(mag / mag.max() + 1e-10)


def mel_db(y):
    """Mel-spectrogram in dB: short FFTs over time, grouped into Mel bands."""
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(m, ref=np.max)


def pitch(y):
    """Fundamental frequency (F0) per frame using pYIN; NaN where the frame is unvoiced."""
    f0, _voiced, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=N_FFT, hop_length=HOP)
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    return times, f0


def features(y):
    """A few numbers that describe a voice."""
    _, f0 = pitch(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP)
    return {
        "duration_s": len(y) / SR,
        "f0_median_hz": float(np.nanmedian(f0)),
        "f0_range_hz": float(np.nanpercentile(f0, 95) - np.nanpercentile(f0, 5)),
        "voiced_frac": float(np.mean(~np.isnan(f0))),
        "centroid_hz": float(np.median(centroid)),
    }
