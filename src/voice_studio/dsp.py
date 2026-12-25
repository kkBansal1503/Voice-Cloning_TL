"""Core audio DSP statistics, FFT spectrum analysis, and waveform/FFT plotting.

Week 1 Push 1 concepts:
    - Waveform (time domain): amplitude vs time; highlights loudness, pauses, clipping.
    - FFT (frequency domain): Fast Discrete Fourier Transform decomposing the entire clip
      into sinusoids (frequency vs magnitude), losing *when* each frequency occurred.
    - Windowing: multiplying by a Hann window tapers clip edges to zero before the FFT,
      reducing spectral leakage (artificial frequency smear from abrupt cutoffs).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class AudioStats:
    """Summary metrics for a mono audio waveform."""

    sample_rate: int
    nyquist_hz: float
    num_samples: int
    duration_s: float
    peak_abs: float
    peak_dbfs: float
    rms: float
    rms_dbfs: float
    crest_factor_db: float
    clipped_samples: int


def amplitude_to_dbfs(amplitude: float) -> float:
    """Convert linear amplitude in [0, 1] to decibels relative to full scale (dBFS)."""
    return float(20.0 * np.log10(max(amplitude, EPS)))


def compute_audio_stats(waveform: np.ndarray, sample_rate: int) -> AudioStats:
    """Compute time-domain summary metrics for a 1D waveform."""
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")

    num_samples = int(samples.size)
    duration_s = float(num_samples / sample_rate)
    peak_abs = float(np.max(np.abs(samples))) if num_samples else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if num_samples else 0.0
    peak_dbfs = amplitude_to_dbfs(peak_abs)
    rms_dbfs = amplitude_to_dbfs(rms)
    crest_factor_db = float(peak_dbfs - rms_dbfs) if rms > 0 else 0.0
    clipped_samples = int(np.sum(np.abs(samples) >= 0.999))

    return AudioStats(
        sample_rate=int(sample_rate),
        nyquist_hz=float(sample_rate / 2.0),
        num_samples=num_samples,
        duration_s=duration_s,
        peak_abs=peak_abs,
        peak_dbfs=peak_dbfs,
        rms=rms,
        rms_dbfs=rms_dbfs,
        crest_factor_db=crest_factor_db,
        clipped_samples=clipped_samples,
    )


def compute_fft_spectrum(
    waveform: np.ndarray,
    sample_rate: int,
    apply_window: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute single-sided FFT frequency axis, normalized magnitude, and dB spectrum.

    Returns:
        (frequencies_hz, magnitude_linear, magnitude_db)
    """
    samples = np.asarray(waveform, dtype=np.float64).reshape(-1)
    n = samples.size
    if n == 0:
        raise ValueError("Cannot compute FFT of an empty waveform.")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")

    if apply_window:
        window = np.hanning(n)
        signal = samples * window
        norm = max(float(np.sum(window)) / 2.0, EPS)
    else:
        signal = samples
        norm = max(float(n) / 2.0, EPS)

    # rfft returns only non-negative frequencies [0, sr/2] for real-valued signals.
    spectrum = np.fft.rfft(signal)
    magnitude = np.abs(spectrum) / norm
    if magnitude.size > 0:
        magnitude[0] *= 0.5  # DC bin is not doubled in a two-sided-to-one-sided fold.
        if n % 2 == 0 and magnitude.size > 1:
            magnitude[-1] *= 0.5  # Nyquist bin is also unique when n is even.

    frequencies_hz = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    magnitude_db = 20.0 * np.log10(np.maximum(magnitude, EPS))
    return frequencies_hz, magnitude, magnitude_db


def find_top_fft_peaks(
    frequencies_hz: np.ndarray,
    magnitude: np.ndarray,
    top_k: int = 5,
    min_separation_hz: float = 20.0,
    min_db: float = -60.0,
) -> list[tuple[float, float]]:
    """Return up to ``top_k`` dominant (frequency_hz, linear_magnitude) peaks above ``min_db``."""
    if frequencies_hz.size == 0 or magnitude.size == 0:
        return []

    order = np.argsort(magnitude)[::-1]
    peaks: list[tuple[float, float]] = []
    for idx in order:
        freq = float(frequencies_hz[idx])
        mag = float(magnitude[idx])
        if freq <= 0.0:
            continue
        if amplitude_to_dbfs(mag) < min_db:
            break
        if any(abs(freq - existing_freq) < min_separation_hz for existing_freq, _ in peaks):
            continue
        peaks.append((freq, mag))
        if len(peaks) >= top_k:
            break
    return peaks


def plot_waveform_and_fft(
    waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str = "Audio Waveform & FFT Spectrum",
    max_freq_hz: float | None = None,
) -> Path:
    """Save a 2-panel PNG showing the time-domain waveform and FFT magnitude spectrum."""
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    times_s = np.arange(samples.size, dtype=np.float64) / sample_rate
    freqs_hz, magnitude, magnitude_db = compute_fft_spectrum(samples, sample_rate)
    peaks = find_top_fft_peaks(freqs_hz, magnitude, top_k=3)

    fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(10, 6.5), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax_wave.plot(times_s, samples, color="#2563eb", linewidth=0.7)
    ax_wave.set_title("Time Domain — Waveform (amplitude vs time)")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.grid(True, alpha=0.25)

    freq_limit = float(max_freq_hz) if max_freq_hz is not None else float(sample_rate / 2.0)
    mask = freqs_hz <= freq_limit
    ax_fft.plot(freqs_hz[mask], magnitude_db[mask], color="#0f766e", linewidth=0.9)
    for freq, mag in peaks:
        if freq <= freq_limit:
            mag_db = amplitude_to_dbfs(mag)
            ax_fft.scatter([freq], [mag_db], color="#dc2626", s=24, zorder=5)
            ax_fft.annotate(
                f"{freq:.1f} Hz",
                xy=(freq, mag_db),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.5,
                color="#991b1b",
            )

    ax_fft.set_title("Frequency Domain — FFT Magnitude Spectrum (Hann-windowed)")
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Magnitude (dBFS)")
    ax_fft.set_xlim(0.0, freq_limit)
    ax_fft.set_ylim(-120.0, 5.0)
    ax_fft.grid(True, alpha=0.25)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path
