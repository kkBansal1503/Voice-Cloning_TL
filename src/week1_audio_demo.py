"""Week 1 CLI tool: WAV preprocessing, FFT, STFT, Log-Mel spectrogram, and visual export."""

import argparse
from pathlib import Path
from typing import Optional

from audio_io import load_wav, peak_normalize, save_wav, trim_silence
from spectral import (
    compute_fft,
    compute_log_mel_spectrogram,
    compute_stft,
    find_top_spectral_peaks,
    format_audio_summary,
    summarize_audio,
)
from synthetic_audio import generate_harmonic_tones_sample, generate_speech_like_sample
from visualize import save_audio_analysis_dashboard


def analyze_clip(
    clip_name: str,
    signal,
    sr: int,
    output_png: Optional[str] = None,
    apply_trim: bool = False,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> None:
    """Run full Week 1 spectral pipeline on a signal, print summary, and optionally export PNG."""
    raw_norm = peak_normalize(signal)
    trimmed, trim_bounds = trim_silence(raw_norm, top_db=30.0)
    active = trimmed if apply_trim else raw_norm

    freqs, mag, mag_db = compute_fft(active, sr)
    peaks = find_top_spectral_peaks(freqs, mag, k=4)
    stft_times, stft_freqs, stft_mag = compute_stft(active, sr, n_fft=n_fft, hop_length=hop_length)
    mel_times, _, log_mel_db = compute_log_mel_spectrogram(
        active, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    summary = summarize_audio(active, sr)

    print(format_audio_summary(clip_name, summary, peaks))
    print(
        f"  STFT shape: {stft_mag.shape}  |  Log-Mel shape: {log_mel_db.shape}  |  "
        f"Active window: {trim_bounds[0]/sr:.2f}s - {trim_bounds[1]/sr:.2f}s"
    )

    if output_png:
        saved = save_audio_analysis_dashboard(
            output_path=output_png,
            clip_name=clip_name,
            signal=raw_norm if not apply_trim else active,
            sr=sr,
            trim_bounds=None if apply_trim else trim_bounds,
            fft_freqs=freqs,
            fft_db=mag_db,
            top_peaks_hz=peaks,
            stft_times=stft_times,
            stft_freqs=stft_freqs,
            stft_mag=stft_mag,
            mel_times=mel_times,
            log_mel_db=log_mel_db,
            summary=summary,
        )
        print(f"  Saved visual dashboard: {saved}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 1: Audio fundamentals — Waveform, FFT, STFT, and Log-Mel Spectrograms."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to a WAV file to analyze.")
    parser.add_argument(
        "--generate-samples",
        action="store_true",
        help="Generate standard speech-like & harmonic WAV references and analyze both.",
    )
    parser.add_argument("--sr", type=int, default=22050, help="Target sample rate in Hz (default: 22050).")
    parser.add_argument("--n-fft", type=int, default=1024, help="FFT window size (default: 1024).")
    parser.add_argument("--hop-length", type=int, default=256, help="STFT hop length (default: 256).")
    parser.add_argument("--n-mels", type=int, default=80, help="Number of Mel bands (default: 80).")
    parser.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence before analysis.")
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Path for PNG dashboard (for --input) or output directory (for --generate-samples).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.generate_samples or args.input is None:
        out_dir = Path(args.save_output) if args.save_output else Path("outputs")
        data_dir = Path("data")

        speech = generate_speech_like_sample(sr=args.sr)
        speech_wav = save_wav(str(data_dir / "sample_speech.wav"), speech, sr=args.sr)
        analyze_clip(
            clip_name=speech_wav.name,
            signal=speech,
            sr=args.sr,
            output_png=str(out_dir / "week1_speech_analysis.png"),
            apply_trim=args.trim_silence,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
            n_mels=args.n_mels,
        )

        tones = generate_harmonic_tones_sample(sr=args.sr)
        tones_wav = save_wav(str(data_dir / "sample_tones.wav"), tones, sr=args.sr)
        analyze_clip(
            clip_name=tones_wav.name,
            signal=tones,
            sr=args.sr,
            output_png=str(out_dir / "week1_tones_analysis.png"),
            apply_trim=args.trim_silence,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
            n_mels=args.n_mels,
        )
        return 0

    signal, sr = load_wav(args.input, target_sr=args.sr)
    analyze_clip(
        clip_name=Path(args.input).name,
        signal=signal,
        sr=sr,
        output_png=args.save_output,
        apply_trim=args.trim_silence,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
