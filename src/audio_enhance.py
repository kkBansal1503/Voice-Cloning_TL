"""Week 3: Audio enhancement pipeline — high-pass rumble removal, STFT spectral-subtraction denoising, and loudness limiting."""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from audio_io import peak_normalize


@dataclass
class AudioQualityMetrics:
    """Objective quality diagnostics for an audio clip."""

    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    estimated_snr_db: float
    duration_sec: float


def remove_dc_offset(signal: np.ndarray) -> np.ndarray:
    """Remove any DC bias from a 1D audio signal."""
    if len(signal) == 0:
        return signal.astype(np.float32)
    return (signal - float(np.mean(signal))).astype(np.float32)


def highpass_fft_filter(
    signal: np.ndarray,
    sr: int,
    cutoff_hz: float = 75.0,
    transition_hz: float = 25.0,
) -> np.ndarray:
    """Remove low-frequency hum and mic-handling rumble using a smooth raised-cosine FFT high-pass."""
    n = len(signal)
    if n < 32 or cutoff_hz <= 0:
        return signal.astype(np.float32)

    spec = np.fft.rfft(signal.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))

    low = max(0.0, cutoff_hz - transition_hz)
    high = cutoff_hz + transition_hz
    gain = np.ones_like(freqs, dtype=np.float64)
    gain[freqs <= low] = 0.0
    trans = (freqs > low) & (freqs < high)
    if np.any(trans):
        gain[trans] = 0.5 * (1.0 - np.cos(np.pi * (freqs[trans] - low) / max(1e-6, high - low)))

    filtered = np.fft.irfft(spec * gain, n=n)
    return filtered.astype(np.float32)


def denoise_spectral_subtraction(
    signal: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    alpha: float = 2.0,
    floor_beta: float = 0.04,
) -> np.ndarray:
    """
    Remove stationary background room hiss/hum via STFT spectral subtraction with
    exact Hann-windowed overlap-add (OLA) reconstruction.
    """
    n = len(signal)
    if n < n_fft:
        return signal.astype(np.float32)

    # Pad ends so every sample is covered symmetrically by overlapping windows
    pad_left = n_fft // 2
    pad_right = n_fft
    padded = np.pad(signal.astype(np.float64), (pad_left, pad_right), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop_length

    window = np.hanning(n_fft).astype(np.float64)
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    ).copy()

    stft = np.fft.rfft(frames * window[None, :], axis=1)  # (n_frames, n_bins)
    mag = np.abs(stft)
    phase = np.angle(stft)

    # Estimate noise spectrum from the quietest 15% of frames (robust without needing a separate noise clip)
    frame_energy = np.mean(mag * mag, axis=1)
    n_noise_frames = max(3, int(round(0.15 * n_frames)))
    quiet_idx = np.argsort(frame_energy)[:n_noise_frames]
    noise_mag = np.mean(mag[quiet_idx], axis=0, keepdims=True)

    # Over-subtraction with smooth spectral floor prevents musical-noise artifacts
    clean_mag = np.maximum(mag - alpha * noise_mag, floor_beta * mag)
    clean_stft = clean_mag * np.exp(1j * phase)
    inv_frames = np.fft.irfft(clean_stft, n=n_fft, axis=1) * window[None, :]

    # Overlap-add reconstruction with exact squared-window normalization
    out = np.zeros(len(padded), dtype=np.float64)
    norm = np.zeros(len(padded), dtype=np.float64)
    win_sq = window * window
    for i in range(n_frames):
        pos = i * hop_length
        out[pos : pos + n_fft] += inv_frames[i]
        norm[pos : pos + n_fft] += win_sq

    out = out / np.maximum(norm, 1e-8)
    return out[pad_left : pad_left + n].astype(np.float32)


def loudness_normalize_and_limit(
    signal: np.ndarray,
    target_rms_db: float = -18.0,
    peak_ceiling: float = 0.95,
) -> np.ndarray:
    """
    Normalize active speech RMS loudness to `target_rms_db` (dBFS) and apply a gentle
    soft-knee limiter so peaks stay cleanly below `peak_ceiling` without hard clipping.
    """
    if len(signal) == 0:
        return signal.astype(np.float32)

    # Compute RMS on active samples (above -35 dB of peak) so silence doesn't skew loudness
    peak = float(np.max(np.abs(signal)))
    if peak < 1e-8:
        return signal.astype(np.float32)

    active = np.abs(signal) > (peak * 0.03)
    ref_samples = signal[active] if np.any(active) else signal
    curr_rms = float(np.sqrt(np.mean(ref_samples * ref_samples) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(10.0, target_rms / max(curr_rms, 1e-9))

    scaled = signal.astype(np.float64) * gain
    # Smooth soft-knee limiting above 0.85 * peak_ceiling
    knee = 0.85 * peak_ceiling
    headroom = peak_ceiling - knee
    limited = np.where(
        np.abs(scaled) <= knee,
        scaled,
        np.sign(scaled) * (knee + headroom * np.tanh((np.abs(scaled) - knee) / max(1e-6, headroom))),
    )
    return np.clip(limited, -peak_ceiling, peak_ceiling).astype(np.float32)


def enhance_reference_audio(
    signal: np.ndarray,
    sr: int = 22050,
    denoise: bool = True,
    highpass_hz: float = 75.0,
    target_rms_db: float = -18.0,
) -> np.ndarray:
    """Full Week 3 audio preprocessing chain: DC removal -> high-pass -> denoise -> loudness limit."""
    out = remove_dc_offset(signal)
    if highpass_hz > 0:
        out = highpass_fft_filter(out, sr=sr, cutoff_hz=highpass_hz)
    if denoise:
        out = denoise_spectral_subtraction(out, sr=sr)
    out = loudness_normalize_and_limit(out, target_rms_db=target_rms_db)
    return out


def estimate_snr_db(signal: np.ndarray, sr: int = 22050, frame_ms: float = 30.0) -> float:
    """Blind SNR estimate comparing top-25% active speech frames vs. bottom-15% noise-floor frames."""
    win = max(128, int(round(sr * frame_ms / 1000.0)))
    if len(signal) < win * 4:
        return 0.0
    n_frames = len(signal) // win
    trimmed = signal[: n_frames * win].reshape(n_frames, win)
    powers = np.mean(trimmed.astype(np.float64) ** 2, axis=1)
    sorted_p = np.sort(powers)
    noise_p = float(np.mean(sorted_p[: max(1, int(0.15 * n_frames))]))
    speech_p = float(np.mean(sorted_p[int(0.75 * n_frames) :]))
    return float(10.0 * np.log10(max(speech_p, 1e-12) / max(noise_p, 1e-12)))


def compute_snr_against_clean(clean: np.ndarray, test: np.ndarray) -> float:
    """Compute exact SNR (dB) of `test` relative to aligned `clean` reference (scale-invariant)."""
    n = min(len(clean), len(test))
    c = clean[:n].astype(np.float64)
    t = test[:n].astype(np.float64)
    denom = float(np.dot(t, t))
    if denom < 1e-12:
        return 0.0
    # Best-fit gain aligns overall loudness before measuring residual noise power
    alpha = float(np.dot(c, t)) / denom
    err = c - alpha * t
    sig_pow = float(np.mean(c * c))
    err_pow = float(np.mean(err * err))
    return float(10.0 * np.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12)))


def evaluate_audio_quality(signal: np.ndarray, sr: int = 22050) -> AudioQualityMetrics:
    """Compute RMS (dBFS), Peak (dBFS), crest factor, estimated SNR, and duration."""
    if len(signal) == 0:
        return AudioQualityMetrics(-80.0, -80.0, 0.0, 0.0, 0.0)
    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2) + 1e-12))
    peak = float(np.max(np.abs(signal)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    peak_db = float(20.0 * np.log10(peak))
    return AudioQualityMetrics(
        rms_dbfs=round(rms_db, 2),
        peak_dbfs=round(peak_db, 2),
        crest_factor_db=round(peak_db - rms_db, 2),
        estimated_snr_db=round(estimate_snr_db(signal, sr=sr), 2),
        duration_sec=round(len(signal) / float(sr), 2),
    )
