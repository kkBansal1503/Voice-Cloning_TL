"""Week 1 spectral analysis: FFT, STFT, Mel filterbank, Log-Mel spectrogram, and summary features."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class AudioSummary:
    """Key time-domain and frequency-domain summary metrics for an audio clip."""

    sample_rate: int
    num_samples: int
    duration_sec: float
    rms_energy: float
    peak_amplitude: float
    zero_crossing_rate: float
    spectral_centroid_hz: float
    dominant_freq_hz: float
    estimated_pitch_hz: float


def compute_fft(
    signal: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the one-sided Hann-windowed FFT of a mono signal.
    Returns (freqs_hz, magnitude_linear, magnitude_db).
    """
    n = len(signal)
    if n == 0:
        empty = np.array([], dtype=np.float32)
        return empty, empty, empty

    window = np.hanning(n).astype(np.float32)
    windowed = signal * window
    spectrum = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr)).astype(np.float32)

    # Coherent gain compensation for Hann window (~0.5)
    mag = (2.0 * np.abs(spectrum) / max(1.0, float(np.sum(window)))).astype(np.float32)
    mag_db = (20.0 * np.log10(np.maximum(mag, 1e-9))).astype(np.float32)
    return freqs, mag, mag_db


def compute_stft(
    signal: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Short-Time Fourier Transform (STFT) magnitude spectrogram with Hann windowing.
    Returns (times_sec, freqs_hz, mag_spectrogram) with shape (n_fft // 2 + 1, num_frames).
    """
    if len(signal) < n_fft:
        padded = np.pad(signal, (0, n_fft - len(signal)))
    else:
        padded = signal

    n_frames = 1 + (len(padded) - n_fft) // hop_length
    window = np.hanning(n_fft).astype(np.float32)

    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    ).copy()

    stft_complex = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(stft_complex).T.astype(np.float32)  # (freq_bins, time_frames)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    times = ((np.arange(n_frames) * hop_length + n_fft / 2.0) / float(sr)).astype(np.float32)
    return times, freqs, mag


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to HTK Mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert HTK Mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int,
    n_fft: int = 1024,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """
    Build an (n_mels, n_fft // 2 + 1) triangular Mel filterbank matrix,
    area-normalized (Slaney-style) for perceptually balanced spectral energy.
    """
    nyquist = sr / 2.0
    fmax = min(fmax, nyquist)
    n_bins = n_fft // 2 + 1

    mel_points = np.linspace(hz_to_mel(np.array([fmin]))[0], hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        if f_center <= f_left or f_right <= f_center:
            continue

        left_slope = (fft_freqs - f_left) / (f_center - f_left)
        right_slope = (f_right - fft_freqs) / (f_right - f_center)
        tri = np.maximum(0.0, np.minimum(left_slope, right_slope))

        # Area normalization
        enorm = 2.0 / (f_right - f_left)
        fb[m] = (tri * enorm).astype(np.float32)

    return fb


def compute_log_mel_spectrogram(
    signal: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 40.0,
    fmax: float = 8000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Log-Mel Spectrogram (in dB, normalized to peak 0 dB with -80 dB floor).
    Returns (times_sec, mel_freqs_hz, log_mel_db) with shape (n_mels, num_frames).
    """
    times, _, stft_mag = compute_stft(signal, sr=sr, n_fft=n_fft, hop_length=hop_length)
    power = stft_mag ** 2
    mel_fb = build_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel_power = np.dot(mel_fb, power)

    ref = max(float(np.max(mel_power)), 1e-10)
    log_mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10) / ref)
    log_mel_db = np.maximum(log_mel_db, -80.0).astype(np.float32)

    mel_centers = mel_to_hz(
        np.linspace(
            hz_to_mel(np.array([fmin]))[0],
            hz_to_mel(np.array([min(fmax, sr / 2.0)]))[0],
            n_mels,
        )
    ).astype(np.float32)
    return times, mel_centers, log_mel_db


def estimate_pitch_autocorr(
    signal: np.ndarray,
    sr: int,
    fmin: float = 75.0,
    fmax: float = 500.0,
) -> float:
    """Estimate fundamental pitch (F0 in Hz) on the loudest active segment via autocorrelation."""
    if len(signal) < 512:
        return 0.0

    # Pick a 40ms window centered around peak energy
    win_len = min(len(signal), int(0.04 * sr))
    step = max(1, win_len // 4)
    best_pos = 0
    best_energy = -1.0
    for pos in range(0, max(1, len(signal) - win_len + 1), step):
        seg = signal[pos : pos + win_len]
        energy = float(np.dot(seg, seg))
        if energy > best_energy:
            best_energy = energy
            best_pos = pos

    frame = signal[best_pos : best_pos + win_len]
    frame = frame - np.mean(frame)
    if float(np.max(np.abs(frame))) < 1e-6:
        return 0.0

    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    min_lag = max(1, int(sr / fmax))
    max_lag = min(len(corr) - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return 0.0

    peak_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
    if corr[peak_lag] <= 0.15 * corr[0]:
        return 0.0
    return float(sr) / float(peak_lag)


def summarize_audio(signal: np.ndarray, sr: int) -> AudioSummary:
    """Compute core Week 1 audio diagnostics (RMS, ZCR, centroid, dominant freq, F0)."""
    n = len(signal)
    duration = n / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(signal * signal) + 1e-12)) if n > 0 else 0.0
    peak = float(np.max(np.abs(signal))) if n > 0 else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(signal))))) if n > 1 else 0.0

    freqs, mag, _ = compute_fft(signal, sr)
    if len(mag) > 0 and float(np.sum(mag)) > 1e-12:
        centroid = float(np.sum(freqs * mag) / np.sum(mag))
        # Ignore DC bin 0 when picking dominant frequency
        dom_idx = 1 + int(np.argmax(mag[1:])) if len(mag) > 1 else 0
        dominant_hz = float(freqs[dom_idx])
    else:
        centroid = 0.0
        dominant_hz = 0.0

    pitch_hz = estimate_pitch_autocorr(signal, sr)
    return AudioSummary(
        sample_rate=sr,
        num_samples=n,
        duration_sec=duration,
        rms_energy=rms,
        peak_amplitude=peak,
        zero_crossing_rate=zcr,
        spectral_centroid_hz=centroid,
        dominant_freq_hz=dominant_hz,
        estimated_pitch_hz=pitch_hz,
    )


def format_audio_summary(name: str, summary: AudioSummary, top_peaks_hz: List[float]) -> str:
    """Format audio diagnostics into a clean, readable terminal block."""
    peaks_str = ", ".join(f"{f:.1f} Hz" for f in top_peaks_hz) if top_peaks_hz else "N/A"
    lines = [
        f"Audio Analysis Summary: {name}",
        "-" * 56,
        f"  Sample Rate       : {summary.sample_rate} Hz",
        f"  Duration          : {summary.duration_sec:.2f} s ({summary.num_samples} samples)",
        f"  RMS / Peak Amp    : {summary.rms_energy:.4f} / {summary.peak_amplitude:.4f}",
        f"  Zero-Crossing Rate: {summary.zero_crossing_rate:.4f}",
        f"  Spectral Centroid : {summary.spectral_centroid_hz:.1f} Hz",
        f"  Dominant Freq     : {summary.dominant_freq_hz:.1f} Hz",
        f"  Estimated Pitch F0: {summary.estimated_pitch_hz:.1f} Hz",
        f"  Top Spectral Peaks: {peaks_str}",
        "-" * 56,
    ]
    return "\n".join(lines)


def find_top_spectral_peaks(
    freqs: np.ndarray,
    mag: np.ndarray,
    k: int = 4,
    min_separation_hz: float = 120.0,
) -> List[float]:
    """Extract top-k distinct frequency peaks (highest magnitude first) separated by `min_separation_hz`."""
    if len(mag) < 3:
        return []
    order = np.argsort(mag[1:])[::-1] + 1
    peaks: List[float] = []
    for idx in order:
        f = float(freqs[idx])
        if f < 40.0:
            continue
        if all(abs(f - p) >= min_separation_hz for p in peaks):
            peaks.append(f)
            if len(peaks) >= k:
                break
    return peaks
