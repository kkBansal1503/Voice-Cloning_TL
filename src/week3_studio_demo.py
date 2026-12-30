"""Week 3 CLI studio: audio denoising, parameter tuning sweep, and 3-speaker verification matrix."""

import argparse
import json
from pathlib import Path
import numpy as np

from audio_enhance import (
    compute_snr_against_clean,
    enhance_reference_audio,
    evaluate_audio_quality,
)
from audio_io import load_wav, save_wav
from cloner import CloneParams, VoiceCloner
from speaker_encoder import compute_speaker_similarity
from spectral import compute_log_mel_spectrogram
from synthetic_audio import add_realistic_room_noise, generate_speaker_reference
from visualize import save_denoising_comparison_dashboard, save_multispeaker_matrix_dashboard

DEFAULT_TEXT = "Week three multi speaker tuning and denoised voice cloning studio"


def run_week3_benchmark(
    output_dir: str = "outputs/week3",
    text: str = DEFAULT_TEXT,
    backend: str = "local",
    sr: int = 22050,
) -> dict:
    """
    Execute the complete Week 3 evaluation suite:
      1. Denoising benchmark on noisy room audio (`data/speaker_noisy.wav`)
      2. 3x3 Multi-Speaker Verification Matrix (Low / Mid / High voices)
      3. Speaking-rate (0.8x / 1.0x / 1.25x) & Pitch-shift (-2 / 0 / +2 st) sweeps
    Exports WAVs, 2 visual PNG dashboards, and `week3_metrics.json`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate 3 distinct speaker references + 1 noisy reference clip
    speaker_keys = ["low", "mid", "high"]
    speaker_labels = ["Low (122Hz)", "Mid (174Hz)", "High (242Hz)"]
    short_labels = ["Low", "Mid", "High"]
    ref_paths = {}
    clean_signals = {}
    for key in speaker_keys:
        sig = generate_speaker_reference(key, sr=sr)
        clean_signals[key] = sig
        ref_paths[key] = save_wav(str(data_dir / f"speaker_{key}.wav"), sig, sr=sr)

    noisy_sig = add_realistic_room_noise(clean_signals["low"], sr=sr, target_snr_db=8.0, seed=77)
    noisy_wav = save_wav(str(data_dir / "speaker_noisy.wav"), noisy_sig, sr=sr)
    enhanced_sig = enhance_reference_audio(noisy_sig, sr=sr, denoise=True, highpass_hz=75.0, target_rms_db=-18.0)
    save_wav(str(out_dir / "enhanced_speaker_noisy.wav"), enhanced_sig, sr=sr)

    noisy_snr = compute_snr_against_clean(clean_signals["low"], noisy_sig)
    enhanced_snr = compute_snr_against_clean(clean_signals["low"], enhanced_sig)
    snr_gain = enhanced_snr - noisy_snr

    noisy_t, _, noisy_mel = compute_log_mel_spectrogram(noisy_sig, sr=sr)
    enh_t, _, enh_mel = compute_log_mel_spectrogram(enhanced_sig, sr=sr)
    denoise_png = save_denoising_comparison_dashboard(
        output_path=str(out_dir / "week3_denoising_enhancement.png"),
        noisy_sig=noisy_sig,
        enhanced_sig=enhanced_sig,
        sr=sr,
        noisy_mel=noisy_mel,
        noisy_times=noisy_t,
        enh_mel=enh_mel,
        enh_times=enh_t,
        noisy_snr_db=noisy_snr,
        enhanced_snr_db=enhanced_snr,
    )

    # 2. 3x3 Multi-Speaker Cloning & Similarity Matrix
    cloner = VoiceCloner(backend=backend, sr=sr)
    results = {}
    for key in speaker_keys:
        results[key] = cloner.clone(
            text=text,
            reference_wav=str(ref_paths[key]),
            output_wav=str(out_dir / f"cloned_speaker_{key}.wav"),
            speaker_name=key,
            params=CloneParams(denoise_reference=True, target_rms_db=-18.0),
        )

    sim_matrix = np.zeros((3, 3), dtype=np.float32)
    for r, k_clone in enumerate(speaker_keys):
        for c, k_ref in enumerate(speaker_keys):
            sim_matrix[r, c] = compute_speaker_similarity(
                results[k_clone].cloned_profile,
                results[k_ref].ref_profile,
            )

    diag_hits = int(sum(1 for r in range(3) if int(np.argmax(sim_matrix[r])) == r))

    # 3. Parameter Tuning Sweeps on Mid speaker (speaking rate & pitch shift)
    mid_ref = str(ref_paths["mid"])
    res_slow = cloner.clone(text, mid_ref, str(out_dir / "tuned_rate_slow.wav"), params=CloneParams(speaking_rate=0.80))
    res_norm = results["mid"]
    res_fast = cloner.clone(text, mid_ref, str(out_dir / "tuned_rate_fast.wav"), params=CloneParams(speaking_rate=1.25))

    res_pdown = cloner.clone(text, mid_ref, str(out_dir / "tuned_pitch_down.wav"), params=CloneParams(pitch_shift_semitones=-2.0))
    res_pup = cloner.clone(text, mid_ref, str(out_dir / "tuned_pitch_up.wav"), params=CloneParams(pitch_shift_semitones=+2.0))

    norm_sig, _ = load_wav(res_norm.output_wav, target_sr=sr)
    qual = evaluate_audio_quality(norm_sig, sr=sr)

    tuning_summary = {
        "backend_used": res_norm.backend_used,
        "noisy_reference_wav": str(noisy_wav),
        "noisy_snr_db": round(noisy_snr, 2),
        "enhanced_snr_db": round(enhanced_snr, 2),
        "snr_gain_db": round(snr_gain, 2),
        "speakers": speaker_labels,
        "similarity_matrix": [[round(float(v), 4) for v in row] for row in sim_matrix],
        "diag_hits": diag_hits,
        "rate_slow_sec": round(res_slow.duration_sec, 2),
        "rate_normal_sec": round(res_norm.duration_sec, 2),
        "rate_fast_sec": round(res_fast.duration_sec, 2),
        "pitch_down_f0": round(res_pdown.cloned_profile.median_f0_hz, 1),
        "pitch_base_f0": round(res_norm.cloned_profile.median_f0_hz, 1),
        "pitch_up_f0": round(res_pup.cloned_profile.median_f0_hz, 1),
        "output_rms_dbfs": qual.rms_dbfs,
        "output_peak_dbfs": qual.peak_dbfs,
    }

    matrix_png = save_multispeaker_matrix_dashboard(
        output_path=str(out_dir / "week3_multispeaker_matrix.png"),
        speaker_names=short_labels,
        sim_matrix=sim_matrix,
        tuning_summary=tuning_summary,
    )

    json_path = out_dir / "week3_metrics.json"
    json_path.write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")

    print("Week 3 Audio Enhancement, Multi-Speaker Matrix & Tuning Benchmark")
    print("-" * 68)
    print(f"  Denoising SNR     : {noisy_snr:.1f} dB -> {enhanced_snr:.1f} dB (Gain: +{snr_gain:.1f} dB)")
    print(f"  3x3 Top-1 Matches : {diag_hits}/3 speakers correctly matched")
    print(f"  Speaking Rate     : 0.80x={res_slow.duration_sec:.2f}s | 1.00x={res_norm.duration_sec:.2f}s | 1.25x={res_fast.duration_sec:.2f}s")
    print(f"  Pitch Shift (Mid) : -2st={tuning_summary['pitch_down_f0']:.1f}Hz | 0st={tuning_summary['pitch_base_f0']:.1f}Hz | +2st={tuning_summary['pitch_up_f0']:.1f}Hz")
    print("-" * 68)
    print(f"  Saved denoising dashboard : {denoise_png}")
    print(f"  Saved matrix dashboard    : {matrix_png}")
    print(f"  Saved metrics JSON        : {json_path}")
    return tuning_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 3: Denoised, tunable multi-speaker voice cloning CLI.")
    parser.add_argument("--speaker", type=str, default=None, help="Path to reference speaker WAV clip.")
    parser.add_argument("--text", type=str, default=DEFAULT_TEXT, help="Text to synthesize.")
    parser.add_argument("--output", type=str, default="outputs/week3/custom_clone.wav", help="Output WAV path.")
    parser.add_argument("--backend", choices=["auto", "xtts", "local"], default="auto", help="Backend (default: auto).")
    parser.add_argument("--rate", type=float, default=1.0, help="Speaking rate multiplier (0.75 - 1.35).")
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="Pitch shift in semitones (-4.0 to +4.0).")
    parser.add_argument("--timbre", type=float, default=0.65, help="Timbre transfer strength (0.20 - 0.95).")
    parser.add_argument("--denoise", action="store_true", help="Apply high-pass + spectral-subtraction denoising to reference.")
    parser.add_argument("--benchmark-week3", action="store_true", help="Run full Week 3 denoising, 3x3 matrix & tuning suite.")
    parser.add_argument("--save-output", type=str, default="outputs/week3", help="Output folder for --benchmark-week3.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.benchmark_week3 or args.speaker is None:
        run_week3_benchmark(output_dir=args.save_output, text=args.text, backend=args.backend)
        return 0

    cloner = VoiceCloner(backend=args.backend)
    params = CloneParams(
        speaking_rate=args.rate,
        pitch_shift_semitones=args.pitch_shift,
        timbre_strength=args.timbre,
        denoise_reference=args.denoise,
    )
    res = cloner.clone(text=args.text, reference_wav=args.speaker, output_wav=args.output, params=params)
    print(f"Backend: {res.backend_used} | Output: {res.output_wav} ({res.duration_sec:.2f}s)")
    print(f"Ref F0: {res.ref_profile.median_f0_hz:.1f} Hz -> Cloned F0: {res.cloned_profile.median_f0_hz:.1f} Hz | Sim: {res.speaker_similarity:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
