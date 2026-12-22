"""Week 1: waveform, FFT, Mel-spectrogram and pitch analysis."""

import argparse
from pathlib import Path

from preprocessing import load_audio
from features import (
    compute_fft, compute_mel_spectrogram, compute_pitch, compute_statistics,
)
from visualization import plot_analyses

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def print_statistics(path, sr, stats):
    """Display measured characteristics of the trimmed audio."""
    mean_f0 = stats["mean_f0"]
    pitch_text = f"{mean_f0:.2f} Hz" if mean_f0 is not None else "N/A"

    print(f"\n{path}")
    print(f"  Analysis sample rate: {sr} Hz")
    print(f"  Duration after trimming: {stats['duration']:.2f} s")
    print(f"  RMS amplitude: {stats['rms']:.4f}")
    print(f"  Mean voiced F0: {pitch_text}")
    print(f"  Mean spectral centroid: {stats['centroid']:.2f} Hz")


def analyze_audio(file_paths, output_dir=OUTPUT_DIR, show=False):
    """Analyze one file or compare two recordings in one figure."""
    paths = [Path(p) for p in file_paths]
    if not 1 <= len(paths) <= 2:
        raise ValueError("Supply one or two recordings.")

    analyses = []

    for path in paths:
        y, sr = load_audio(str(path))
        freqs, mag_db = compute_fft(y, sr)
        mel_db = compute_mel_spectrogram(y, sr)
        times, f0 = compute_pitch(y, sr)
        stats = compute_statistics(y, sr, f0)
        analyses.append((path, y, sr, freqs, mag_db, mel_db, times, f0, stats))
        print_statistics(path, sr, stats)

    out_path = plot_analyses(analyses, output_dir, show)
    print(f"\nSaved plot to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_files", nargs="+", help="One or two audio paths")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--show", action="store_true", help="Display the plot")
    args = parser.parse_args()

    if len(args.audio_files) > 2:
        parser.error("Supply one or two recordings.")

    try:
        analyze_audio(args.audio_files, args.output_dir, args.show)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Audio analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
