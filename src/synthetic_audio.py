"""Synthetic speech-like formant & harmonic calibration audio generators for Week 1."""

from typing import List, Tuple
import numpy as np

from audio_io import peak_normalize


def _synthesize_vowel_syllable(
    duration_sec: float,
    sr: int,
    f0_start: float,
    f0_end: float,
    formants: List[Tuple[float, float, float]],
) -> np.ndarray:
    """
    Synthesize a voiced vowel segment using a harmonic glottal source shaped by
    Gaussian vocal-tract formant resonances: formants = [(freq_hz, bandwidth_hz, gain), ...].
    """
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)

    # Smooth F0 contour (natural speech prosody)
    f0_t = np.linspace(f0_start, f0_end, n, dtype=np.float64)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)

    signal = np.zeros(n, dtype=np.float64)
    max_harmonics = 28
    for h in range(1, max_harmonics + 1):
        # Average harmonic frequency determines formant amplitude envelope
        f_mid = h * 0.5 * (f0_start + f0_end)
        if f_mid >= sr / 2.0 - 200.0:
            break
        # Glottal spectral tilt (~ -6 dB / octave)
        amp = 1.0 / (h ** 0.85)
        formant_boost = 0.12
        for f_center, bw, gain in formants:
            formant_boost += gain * np.exp(-0.5 * ((f_mid - f_center) / bw) ** 2)
        signal += (amp * formant_boost) * np.sin(h * phase)

    # Smooth attack/release envelope
    fade = max(1, int(0.035 * sr))
    env = np.ones(n, dtype=np.float64)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (signal * env).astype(np.float32)


def generate_speech_like_sample(sr: int = 22050, seed: int = 42) -> np.ndarray:
    """
    Generate a ~2.4 s speech-like 3-syllable utterance (/a/ -> /i/ -> /u/) with
    realistic formant structure (F1/F2/F3), prosodic pitch inflection, subtle breath
    noise, and leading/trailing silence for demonstrating trimming & spectrograms.
    """
    rng = np.random.default_rng(seed)

    lead_sil = np.zeros(int(0.22 * sr), dtype=np.float32)
    short_gap = np.zeros(int(0.11 * sr), dtype=np.float32)
    trail_sil = np.zeros(int(0.24 * sr), dtype=np.float32)

    # Syllable 1: /a/ ("ah") — F1≈730 Hz, F2≈1090 Hz, F3≈2440 Hz
    syl_a = _synthesize_vowel_syllable(
        0.55, sr, f0_start=132.0, f0_end=154.0,
        formants=[(730.0, 95.0, 1.4), (1090.0, 130.0, 1.0), (2440.0, 210.0, 0.45)],
    )
    # Syllable 2: /i/ ("ee") — F1≈290 Hz, F2≈2290 Hz, F3≈3010 Hz
    syl_i = _synthesize_vowel_syllable(
        0.52, sr, f0_start=158.0, f0_end=172.0,
        formants=[(290.0, 75.0, 1.2), (2290.0, 180.0, 1.15), (3010.0, 240.0, 0.55)],
    )
    # Syllable 3: /u/ ("oo") — F1≈320 Hz, F2≈870 Hz, F3≈2240 Hz
    syl_u = _synthesize_vowel_syllable(
        0.62, sr, f0_start=152.0, f0_end=118.0,
        formants=[(320.0, 80.0, 1.35), (870.0, 120.0, 0.95), (2240.0, 210.0, 0.35)],
    )

    clip = np.concatenate([lead_sil, syl_a, short_gap, syl_i, short_gap, syl_u, trail_sil])
    # Add realistic quiet room noise floor (~ -52 dB)
    clip = clip + rng.normal(0.0, 0.0025, size=len(clip)).astype(np.float32)
    return peak_normalize(clip, target_peak=0.92)


def generate_harmonic_tones_sample(sr: int = 22050, duration_sec: float = 2.0) -> np.ndarray:
    """
    Generate a calibration audio clip:
      - First half: steady A4 harmonic chord (440 Hz + 880 Hz + 1320 Hz)
      - Second half: smooth linear chirp from 300 Hz to 2600 Hz
    Ideal for verifying FFT peak accuracy and time-frequency resolution on STFT / Mel plots.
    """
    n_half = int(round(0.5 * duration_sec * sr))
    t1 = np.linspace(0.0, 0.5 * duration_sec, n_half, endpoint=False, dtype=np.float64)
    tones = (
        0.55 * np.sin(2.0 * np.pi * 440.0 * t1)
        + 0.30 * np.sin(2.0 * np.pi * 880.0 * t1)
        + 0.18 * np.sin(2.0 * np.pi * 1320.0 * t1)
    )

    t2 = np.linspace(0.0, 0.5 * duration_sec, n_half, endpoint=False, dtype=np.float64)
    f_start, f_end = 300.0, 2600.0
    k = (f_end - f_start) / (0.5 * duration_sec)
    chirp = 0.65 * np.sin(2.0 * np.pi * (f_start * t2 + 0.5 * k * (t2 ** 2)))

    # Short smooth fade at segment edges to avoid clicks
    fade = int(0.015 * sr)
    for seg in (tones, chirp):
        seg[:fade] *= np.linspace(0.0, 1.0, fade)
        seg[-fade:] *= np.linspace(1.0, 0.0, fade)

    clip = np.concatenate([tones, chirp]).astype(np.float32)
    return peak_normalize(clip, target_peak=0.92)
