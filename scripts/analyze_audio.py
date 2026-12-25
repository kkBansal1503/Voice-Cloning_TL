"""CLI audio analyzer: prints waveform stats + FFT peaks and saves a PNG plot."""

from __future__ import annotations

import argparse
from pathlib import Path

from voice_studio.audio_io import DEFAULT_SAMPLE_RATE, load_audio
from voice_studio.dsp import (
    amplitude_to_dbfs,
    compute_audio_stats,
    compute_fft_spectrum,
    find_top_fft_peaks,
    plot_waveform_and_fft,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze an audio file and output its waveform and FFT spectrum PNG."
    )
    parser.add_argument("audio_path", type=Path, help="Path to input audio file (.wav, etc.).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (default: outputs/<stem>_analysis.png).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Target sample rate for analysis (default: {DEFAULT_SAMPLE_RATE} Hz).",
    )
    parser.add_argument(
        "--max-freq",
        type=float,
        default=2500.0,
        help="Upper frequency limit in Hz for the FFT plot (default: 2500 Hz; pass 0 for full Nyquist).",
    )
    args = parser.parse_args()

    waveform, sr = load_audio(args.audio_path, target_sr=args.sr, mono=True)
    stats = compute_audio_stats(waveform, sr)
    freqs_hz, magnitude, _ = compute_fft_spectrum(waveform, sr)
    peaks = find_top_fft_peaks(freqs_hz, magnitude, top_k=5)

    out_path = args.out or Path("outputs") / f"{args.audio_path.stem}_analysis.png"
    max_freq_hz = None if args.max_freq <= 0 else min(args.max_freq, stats.nyquist_hz)
    plot_waveform_and_fft(
        waveform=waveform,
        sample_rate=sr,
        output_path=out_path,
        title=f"Audio Analysis: {args.audio_path.name}",
        max_freq_hz=max_freq_hz,
    )

    print(f"File:            {args.audio_path}")
    print(f"Sample rate:     {stats.sample_rate} Hz (Nyquist: {stats.nyquist_hz:.1f} Hz)")
    print(f"Samples:         {stats.num_samples}")
    print(f"Duration:        {stats.duration_s:.3f} s")
    print(f"Peak amplitude:  {stats.peak_abs:.4f} ({stats.peak_dbfs:.2f} dBFS)")
    print(f"RMS level:       {stats.rms:.4f} ({stats.rms_dbfs:.2f} dBFS)")
    print(f"Crest factor:    {stats.crest_factor_db:.2f} dB")
    print(f"Clipped samples: {stats.clipped_samples}")
    print("Top FFT peaks:")
    for freq, mag in peaks:
        print(f"  - {freq:8.2f} Hz  ({amplitude_to_dbfs(mag):6.2f} dBFS)")
    print(f"Saved plot:      {out_path}")


if __name__ == "__main__":
    main()
