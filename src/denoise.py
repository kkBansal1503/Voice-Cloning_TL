import argparse
import math
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf

from src.mel_demo import compute_mel_db, load_and_resample, plot_voice_comparison
from src.waveform_demo import compute_audio_stats, load_audio


def estimate_noise_sample(
    y,
    sr,
    frame_sec=0.05,
    percentile=20.0,
    min_rms=1e-4,
    quiet_ratio=0.3,
):
    """Pick quiet non-silent frames to model background room noise.

    Returns a 1D float32 noise sample if clear quiet gaps exist, else None.
    """
    y = np.asarray(y, dtype=np.float32)
    frame_len = max(1, int(frame_sec * sr))
    num_frames = len(y) // frame_len

    if num_frames < 2:
        return None

    frames = y[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))

    active = np.where(frame_rms > min_rms)[0]
    if active.size < 2:
        return None

    active_rms = frame_rms[active]
    threshold = float(np.percentile(active_rms, percentile))
    quiet_idx = active[active_rms <= threshold]

    if quiet_idx.size == 0:
        return None

    if float(np.median(frame_rms[quiet_idx])) >= quiet_ratio * float(np.median(active_rms)):
        return None

    return np.concatenate([frames[i] for i in quiet_idx]).astype(np.float32)


def reduce_noise(y, sr, stationary=True, prop_decrease=0.8, y_noise=None):
    """Apply spectral-gating noise reduction to a 1D audio signal.

    In stationary mode, if ``y_noise`` is omitted, quiet non-silent frames are
    estimated automatically so loud speech is not mistaken for noise. If no
    clear quiet gaps exist, it falls back to non-stationary adaptive mode.
    """
    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1 or y.size == 0:
        raise ValueError("Audio signal must be a non-empty 1D array!")

    if not math.isfinite(sr) or sr <= 0:
        raise ValueError("Sample rate must be a positive finite number!")

    if not math.isfinite(prop_decrease) or not (0.0 <= prop_decrease <= 1.0):
        raise ValueError("prop_decrease must be in the range [0.0, 1.0]!")

    if prop_decrease == 0.0 or float(np.max(np.abs(y))) == 0.0:
        return y.copy()

    noise_clip = None
    use_stationary = bool(stationary)

    if y_noise is not None:
        noise_clip = np.asarray(y_noise, dtype=np.float32)
        if noise_clip.ndim != 1 or noise_clip.size == 0:
            raise ValueError("y_noise must be a non-empty 1D array!")
    elif use_stationary:
        noise_clip = estimate_noise_sample(y, int(sr))
        if noise_clip is None:
            use_stationary = False

    cleaned = nr.reduce_noise(
        y=y,
        sr=int(sr),
        y_noise=noise_clip,
        stationary=use_stationary,
        prop_decrease=float(prop_decrease),
    )

    return np.asarray(cleaned, dtype=np.float32)


def compute_rms_change_db(rms_before, rms_after):
    """Return RMS change in decibels (negative means energy dropped)."""
    if rms_before <= 0.0 or rms_after <= 0.0:
        return None

    return 20.0 * math.log10(rms_after / rms_before)


def denoise_audio_file(
    input_path,
    output_path,
    stationary=True,
    prop_decrease=0.8,
    target_sr=None,
):
    """Load an audio file as mono, reduce noise, and save as 16-bit PCM WAV."""
    if not math.isfinite(prop_decrease) or not (0.0 <= prop_decrease <= 1.0):
        raise ValueError("prop_decrease must be in the range [0.0, 1.0]!")

    if target_sr is not None and (not math.isfinite(target_sr) or target_sr <= 0):
        raise ValueError("target_sr must be a positive finite number!")

    y, orig_sr = load_audio(input_path)
    y = np.asarray(y, dtype=np.float32)
    sr = int(orig_sr)

    if target_sr is not None and sr != int(target_sr):
        y = librosa.resample(y, orig_sr=sr, target_sr=int(target_sr))
        sr = int(target_sr)

    before_stats = compute_audio_stats(y, sr)
    noise_source = "non-stationary (adaptive)"
    auto_noise = None
    if stationary:
        auto_noise = estimate_noise_sample(y, sr)
        noise_source = (
            "stationary (auto quiet frames)"
            if auto_noise is not None
            else "non-stationary (adaptive fallback — no quiet gaps)"
        )

    y_clean = reduce_noise(
        y,
        sr=sr,
        stationary=stationary if auto_noise is not None else False,
        prop_decrease=prop_decrease,
        y_noise=auto_noise,
    )
    after_stats = compute_audio_stats(y_clean, sr)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, np.clip(y_clean, -1.0, 1.0), sr, subtype="PCM_16")

    return {
        "output_path": output_path,
        "orig_sr": int(orig_sr),
        "sample_rate_hz": sr,
        "stationary": bool(stationary),
        "noise_source": noise_source,
        "prop_decrease": float(prop_decrease),
        "before": before_stats,
        "after": after_stats,
        "rms_change_db": compute_rms_change_db(
            before_stats["rms_amplitude"],
            after_stats["rms_amplitude"],
        ),
    }


def compare_denoised(
    raw_path,
    denoised_path,
    output_plot_path,
    target_sr=16000,
    n_fft=1024,
    hop_length=256,
    n_mels=80,
    fmax=None,
    labels=("Original Audio", "Denoised Audio"),
    title="Original vs. Denoised — Mel-Spectrogram Comparison",
):
    """Plot original and denoised audio side by side on a shared Mel scale."""
    if len(labels) != 2:
        raise ValueError("labels must contain exactly two titles!")

    y_raw, _ = load_and_resample(raw_path, target_sr=target_sr)
    y_clean, _ = load_and_resample(denoised_path, target_sr=target_sr)

    mel_raw = compute_mel_db(
        y_raw,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )
    mel_clean = compute_mel_db(
        y_clean,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )

    return plot_voice_comparison(
        mel_raw,
        mel_clean,
        sr=target_sr,
        hop_length=hop_length,
        output_path=output_plot_path,
        fmax=fmax,
        labels=labels,
        title=title,
    )


def print_denoise_report(meta, plot_path=None):
    """Print a concise before-vs-after noise reduction summary."""
    before = meta["before"]
    after = meta["after"]
    mode = meta.get("noise_source") or (
        "stationary" if meta["stationary"] else "non-stationary"
    )

    print("\n----- NOISE REDUCTION SUMMARY -----")
    print(f"Output File:    {meta['output_path']}")
    print(f"Sample Rate:    {meta['orig_sr']} Hz -> {meta['sample_rate_hz']} Hz")
    print(f"Mode:           {mode} (prop_decrease={meta['prop_decrease']:.2f})")
    print(
        f"Before:         duration={before['duration_sec']:.2f} s, "
        f"peak={before['peak_amplitude']:.4f}, rms={before['rms_amplitude']:.4f}"
    )
    print(
        f"After:          duration={after['duration_sec']:.2f} s, "
        f"peak={after['peak_amplitude']:.4f}, rms={after['rms_amplitude']:.4f}"
    )
    if meta["rms_change_db"] is not None:
        print(f"RMS Change:     {meta['rms_change_db']:+.2f} dB")
    else:
        print("RMS Change:     N/A (silent signal)")

    if plot_path is not None:
        print(f"Comparison PNG: {plot_path}")


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Reduce background noise in a WAV clip and plot before vs. after Mel-spectrograms."
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        default="samples/my_voice.wav",
        help="Path to input audio file (default: samples/my_voice.wav).",
    )
    parser.add_argument(
        "--out",
        dest="output_path",
        default="outputs/my_voice_denoised.wav",
        help="Path to save the denoised mono PCM-16 WAV.",
    )
    parser.add_argument(
        "--plot",
        dest="plot_path",
        default="outputs/mel_denoise_comparison.png",
        help="Path to save the side-by-side Mel-spectrogram comparison PNG.",
    )
    parser.add_argument(
        "--prop-decrease",
        type=float,
        default=0.8,
        help="Noise reduction strength from 0.0 to 1.0 (default: 0.8).",
    )
    parser.add_argument(
        "--non-stationary",
        action="store_true",
        help="Use non-stationary mode for changing background noise.",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=None,
        help="Optional target sample rate in Hz (default: keep native rate).",
    )
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)

    meta = denoise_audio_file(
        input_path=args.input_path,
        output_path=args.output_path,
        stationary=not args.non_stationary,
        prop_decrease=args.prop_decrease,
        target_sr=args.sr,
    )

    plot_path = None
    if args.plot_path:
        plot_path = compare_denoised(
            raw_path=args.input_path,
            denoised_path=meta["output_path"],
            output_plot_path=args.plot_path,
        )

    print_denoise_report(meta, plot_path=plot_path)


if __name__ == "__main__":
    main()
