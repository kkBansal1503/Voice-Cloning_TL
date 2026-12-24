"""Generate a deterministic synthetic WAV file (no human voice) for DSP testing.

Default signal: 440 Hz (A4) + 880 Hz (A5 harmonic at half amplitude) at 24 kHz,
with short fade-in/fade-out edges to prevent click artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from voice_studio.audio_io import DEFAULT_SAMPLE_RATE, save_wav


def make_dual_tone(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    duration_s: float = 3.0,
    freq_a_hz: float = 440.0,
    freq_b_hz: float = 880.0,
) -> np.ndarray:
    """Synthesize a clean dual-sinusoid waveform with 20 ms linear edge fades."""
    num_samples = round(sample_rate * duration_s)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    signal = 0.5 * np.sin(2.0 * np.pi * freq_a_hz * t) + 0.25 * np.sin(
        2.0 * np.pi * freq_b_hz * t
    )

    fade_samples = min(int(0.02 * sample_rate), num_samples // 2)
    if fade_samples > 0:
        fade_in = np.linspace(0.0, 1.0, fade_samples)
        fade_out = np.linspace(1.0, 0.0, fade_samples)
        signal[:fade_samples] *= fade_in
        signal[-fade_samples:] *= fade_out

    return signal.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic dual-tone test WAV.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/synth_test.wav"),
        help="Destination WAV path (default: outputs/synth_test.wav).",
    )
    parser.add_argument("--sr", type=int, default=DEFAULT_SAMPLE_RATE, help="Sample rate in Hz.")
    parser.add_argument("--duration", type=float, default=3.0, help="Duration in seconds.")
    parser.add_argument("--freq-a", type=float, default=440.0, help="First tone frequency (Hz).")
    parser.add_argument("--freq-b", type=float, default=880.0, help="Second tone frequency (Hz).")
    args = parser.parse_args()

    waveform = make_dual_tone(
        sample_rate=args.sr,
        duration_s=args.duration,
        freq_a_hz=args.freq_a,
        freq_b_hz=args.freq_b,
    )
    out_path = save_wav(args.out, waveform, args.sr)
    print(
        f"Saved synthetic test WAV: {out_path} "
        f"(sr={args.sr} Hz, duration={args.duration:.2f} s, tones={args.freq_a:g} Hz + {args.freq_b:g} Hz)"
    )


if __name__ == "__main__":
    main()
