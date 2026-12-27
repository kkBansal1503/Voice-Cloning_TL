"""Week 2 CLI demo: End-to-end voice cloning MVP (Coqui XTTS-v2 + zero-GPU local transfer fallback)."""

import argparse
import json
from pathlib import Path

from audio_io import load_wav, save_wav
from cloner import VoiceCloner
from speaker_encoder import compute_speaker_similarity
from spectral import compute_log_mel_spectrogram
from synthetic_audio import generate_speaker_reference
from visualize import save_cloning_comparison_dashboard

DEFAULT_TEXT = "Hello from Tinkering Lab voice cloning week two prototype"


def run_benchmark(
    output_dir: str,
    text: str,
    backend: str = "auto",
    language: str = "en",
    sr: int = 22050,
) -> dict:
    """
    Generate two distinct reference speakers (low baritone vs. high soprano),
    clone the same sentence into both voices, verify speaker similarity & F0 match,
    and export WAV outputs, comparison PNG, and JSON metrics.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    ref_a_sig = generate_speaker_reference("low", sr=sr)
    ref_b_sig = generate_speaker_reference("high", sr=sr)
    ref_a_wav = save_wav(str(data_dir / "speaker_low.wav"), ref_a_sig, sr=sr)
    ref_b_wav = save_wav(str(data_dir / "speaker_high.wav"), ref_b_sig, sr=sr)

    cloner = VoiceCloner(backend=backend, language=language, sr=sr)
    res_a = cloner.clone(text, str(ref_a_wav), str(out_dir / "cloned_speaker_low.wav"), speaker_name="speaker_low")
    res_b = cloner.clone(text, str(ref_b_wav), str(out_dir / "cloned_speaker_high.wav"), speaker_name="speaker_high")

    sim_a_a = res_a.speaker_similarity
    sim_a_b = compute_speaker_similarity(res_a.cloned_profile, res_b.ref_profile)
    sim_b_b = res_b.speaker_similarity
    sim_b_a = compute_speaker_similarity(res_b.cloned_profile, res_a.ref_profile)

    metrics = {
        "backend_used": res_a.backend_used,
        "text": text,
        "language": language,
        "ref_a_f0": round(res_a.ref_profile.median_f0_hz, 2),
        "clone_a_f0": round(res_a.cloned_profile.median_f0_hz, 2),
        "err_a_hz": round(res_a.pitch_error_hz, 2),
        "ref_b_f0": round(res_b.ref_profile.median_f0_hz, 2),
        "clone_b_f0": round(res_b.cloned_profile.median_f0_hz, 2),
        "err_b_hz": round(res_b.pitch_error_hz, 2),
        "sim_a_a": round(sim_a_a, 4),
        "sim_a_b": round(sim_a_b, 4),
        "sim_b_b": round(sim_b_b, 4),
        "sim_b_a": round(sim_b_a, 4),
    }

    clone_a_sig, _ = load_wav(res_a.output_wav, target_sr=sr)
    clone_b_sig, _ = load_wav(res_b.output_wav, target_sr=sr)

    ref_a_t, _, ref_a_mel = compute_log_mel_spectrogram(ref_a_sig, sr=sr)
    clone_a_t, _, clone_a_mel = compute_log_mel_spectrogram(clone_a_sig, sr=sr)
    ref_b_t, _, ref_b_mel = compute_log_mel_spectrogram(ref_b_sig, sr=sr)
    clone_b_t, _, clone_b_mel = compute_log_mel_spectrogram(clone_b_sig, sr=sr)

    png_path = save_cloning_comparison_dashboard(
        output_path=str(out_dir / "week2_cloning_comparison.png"),
        text=text,
        backend_used=res_a.backend_used,
        ref_a_mel=ref_a_mel,
        ref_a_times=ref_a_t,
        clone_a_mel=clone_a_mel,
        clone_a_times=clone_a_t,
        ref_b_mel=ref_b_mel,
        ref_b_times=ref_b_t,
        clone_b_mel=clone_b_mel,
        clone_b_times=clone_b_t,
        metrics=metrics,
    )

    json_path = out_dir / "week2_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Week 2 Voice Cloning Benchmark (Backend: {res_a.backend_used})")
    print("-" * 64)
    print(f"  Speaker A (Low) : Ref F0={metrics['ref_a_f0']:.1f} Hz -> Cloned F0={metrics['clone_a_f0']:.1f} Hz (err={metrics['err_a_hz']:.1f} Hz)")
    print(f"    Similarity    : Same-speaker={metrics['sim_a_a']:.3f}  |  Cross-speaker={metrics['sim_a_b']:.3f}")
    print(f"  Speaker B (High): Ref F0={metrics['ref_b_f0']:.1f} Hz -> Cloned F0={metrics['clone_b_f0']:.1f} Hz (err={metrics['err_b_hz']:.1f} Hz)")
    print(f"    Similarity    : Same-speaker={metrics['sim_b_b']:.3f}  |  Cross-speaker={metrics['sim_b_a']:.3f}")
    print("-" * 64)
    print(f"  Saved WAV outputs: {res_a.output_wav}, {res_b.output_wav}")
    print(f"  Saved dashboard  : {png_path}")
    print(f"  Saved metrics    : {json_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 2: End-to-end voice cloning MVP (Coqui XTTS-v2 or local formant/prosody transfer)."
    )
    parser.add_argument("--speaker", type=str, default=None, help="Path to reference speaker WAV clip.")
    parser.add_argument("--text", type=str, default=DEFAULT_TEXT, help="Target text to synthesize.")
    parser.add_argument("--output", type=str, default="outputs/week2/cloned_output.wav", help="Output WAV path.")
    parser.add_argument("--backend", choices=["auto", "xtts", "local"], default="auto", help="Cloning backend (default: auto).")
    parser.add_argument("--language", type=str, default="en", help="Language code for XTTS-v2 (default: en).")
    parser.add_argument("--sr", type=int, default=22050, help="Audio sample rate in Hz (default: 22050).")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run two-speaker cloning benchmark and export WAVs, comparison PNG & JSON metrics.",
    )
    parser.add_argument("--save-output", type=str, default="outputs/week2", help="Output directory for --benchmark.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.benchmark or args.speaker is None:
        run_benchmark(
            output_dir=args.save_output,
            text=args.text,
            backend=args.backend,
            language=args.language,
            sr=args.sr,
        )
        return 0

    cloner = VoiceCloner(backend=args.backend, language=args.language, sr=args.sr)
    result = cloner.clone(text=args.text, reference_wav=args.speaker, output_wav=args.output)
    print(f"Backend used       : {result.backend_used}")
    print(f"Reference WAV      : {result.reference_wav} (F0={result.ref_profile.median_f0_hz:.1f} Hz)")
    print(f"Cloned Output WAV  : {result.output_wav} ({result.duration_sec:.2f} s, F0={result.cloned_profile.median_f0_hz:.1f} Hz)")
    print(f"Speaker Similarity : {result.speaker_similarity:.3f} (pitch error={result.pitch_error_hz:.1f} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
