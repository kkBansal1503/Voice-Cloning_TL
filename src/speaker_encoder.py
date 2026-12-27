"""Week 2: Speaker voice profile & 160-dim Log-Mel embedding extractor for voice cloning."""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from audio_io import peak_normalize, trim_silence
from spectral import compute_log_mel_spectrogram, compute_stft, estimate_pitch_autocorr, summarize_audio


@dataclass
class SpeakerProfile:
    """Acoustic identity summary extracted from a short reference audio clip."""

    name: str
    sample_rate: int
    duration_sec: float
    median_f0_hz: float
    f0_range_hz: Tuple[float, float]
    spectral_centroid_hz: float
    ltas_linear: np.ndarray
    mel_mean: np.ndarray
    mel_std: np.ndarray
    embedding: np.ndarray


def _estimate_frame_pitches(
    signal: np.ndarray,
    sr: int,
    frame_sec: float = 0.045,
    hop_sec: float = 0.020,
    fmin: float = 75.0,
    fmax: float = 420.0,
) -> np.ndarray:
    """Estimate F0 across voiced frames using short-time autocorrelation."""
    win = max(256, int(round(frame_sec * sr)))
    hop = max(128, int(round(hop_sec * sr)))
    if len(signal) < win:
        f0 = estimate_pitch_autocorr(signal, sr, fmin=fmin, fmax=fmax)
        return np.array([f0], dtype=np.float32) if f0 > 0 else np.array([], dtype=np.float32)

    pitches = []
    min_lag = max(1, int(sr / fmax))
    max_lag = min(win - 1, int(sr / fmin))
    global_rms = float(np.sqrt(np.mean(signal * signal) + 1e-12))

    for pos in range(0, len(signal) - win + 1, hop):
        seg = signal[pos : pos + win]
        seg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if seg_rms < 0.25 * global_rms:
            continue
        centered = seg - np.mean(seg)
        corr = np.correlate(centered, centered, mode="full")[win - 1 :]
        if corr[0] <= 1e-9 or max_lag <= min_lag:
            continue
        peak_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
        if corr[peak_lag] >= 0.30 * corr[0]:
            pitches.append(float(sr) / float(peak_lag))

    return np.array(pitches, dtype=np.float32)


def extract_speaker_profile(
    signal: np.ndarray,
    sr: int = 22050,
    name: str = "speaker",
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> SpeakerProfile:
    """
    Extract a speaker's acoustic profile from a reference audio clip:
      - trims silence & peak-normalizes
      - estimates voiced median F0 and F0 range
      - computes Long-Term Average Spectrum (LTAS) for vocal-tract timbre
      - constructs a 160-dim L2-normalized Log-Mel speaker embedding
    """
    clean = peak_normalize(signal)
    trimmed, _ = trim_silence(clean, top_db=28.0)
    if len(trimmed) < n_fft:
        trimmed = clean

    _, _, stft_mag = compute_stft(trimmed, sr=sr, n_fft=n_fft, hop_length=hop_length)
    # Keep only active (non-silent) frames for robust LTAS & embedding estimation
    frame_energy = np.mean(stft_mag, axis=0)
    active_mask = frame_energy >= 0.15 * float(np.max(frame_energy) + 1e-9)
    if not np.any(active_mask):
        active_mask = np.ones_like(frame_energy, dtype=bool)

    ltas = np.mean(stft_mag[:, active_mask], axis=1).astype(np.float32)
    ltas = ltas / max(float(np.max(ltas)), 1e-8)

    _, _, log_mel_db = compute_log_mel_spectrogram(
        trimmed, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    # Shift [-80, 0] dB -> [0, 80] non-negative energy scale for discriminative cosine similarity
    mel_pos = np.clip(log_mel_db[:, active_mask] + 80.0, 0.0, 80.0)
    mel_mean = np.mean(mel_pos, axis=1).astype(np.float32)
    mel_std = np.std(mel_pos, axis=1).astype(np.float32)

    raw_emb = np.concatenate([mel_mean, mel_std]).astype(np.float32)
    norm = float(np.linalg.norm(raw_emb))
    embedding = (raw_emb / norm) if norm > 1e-9 else raw_emb

    pitches = _estimate_frame_pitches(trimmed, sr=sr)
    if len(pitches) > 0:
        median_f0 = float(np.median(pitches))
        f0_lo = float(np.percentile(pitches, 15))
        f0_hi = float(np.percentile(pitches, 85))
    else:
        median_f0 = estimate_pitch_autocorr(trimmed, sr=sr)
        f0_lo, f0_hi = median_f0 * 0.9, median_f0 * 1.1

    summary = summarize_audio(trimmed, sr=sr)
    return SpeakerProfile(
        name=name,
        sample_rate=sr,
        duration_sec=len(trimmed) / float(sr),
        median_f0_hz=median_f0,
        f0_range_hz=(f0_lo, f0_hi),
        spectral_centroid_hz=summary.spectral_centroid_hz,
        ltas_linear=ltas,
        mel_mean=mel_mean,
        mel_std=mel_std,
        embedding=embedding,
    )


def compute_speaker_similarity(profile_a: SpeakerProfile, profile_b: SpeakerProfile) -> float:
    """Compute cosine similarity in [0, 1] between two 160-dim speaker embeddings."""
    a = profile_a.embedding
    b = profile_b.embedding
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))
