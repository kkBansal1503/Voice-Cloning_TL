from pathlib import Path
from uuid import uuid4

import gradio as gr

from src.compare_clone import compare_audio_clips, prepare_reference_audio
from src.denoise import compare_denoised, denoise_audio_file
from src.mel_demo import compute_mel_db, plot_mel_spectrogram
from src.spectrogram_demo import compute_stft_db, plot_stft_spectrogram
from src.waveform_demo import compute_audio_stats, load_audio, plot_waveform

DEFAULT_OUTPUT_DIR = Path("outputs/studio")


def _require_audio_path(audio_path, field_name="Audio file"):
    """Validate that a Gradio filepath input points to an existing file."""
    if not audio_path:
        raise gr.Error(f"Please upload or record a {field_name.lower()} first.")

    path = Path(audio_path)
    if not path.is_file():
        raise gr.Error(f"{field_name} not found: {path}")

    return path


def _make_run_dir(output_dir, prefix):
    """Create a unique folder per button click so Gradio never serves stale files."""
    run_dir = Path(output_dir) / f"{prefix}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def process_denoise_tab(
    audio_path,
    prop_decrease=0.8,
    stationary=True,
    prepare_for_xtts=False,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Clean background noise (optionally prep for XTTS-v2) and plot Mel comparison."""
    input_path = _require_audio_path(audio_path, "Audio file")

    try:
        prop_val = float(prop_decrease)
    except (TypeError, ValueError) as exc:
        raise gr.Error("Noise reduction strength must be a number between 0.0 and 1.0.") from exc

    run_dir = _make_run_dir(output_dir, "denoise")
    denoised_wav = run_dir / "cleaned.wav"
    comparison_png = run_dir / "mel_denoise_comparison.png"

    try:
        meta = denoise_audio_file(
            input_path=input_path,
            output_path=denoised_wav,
            stationary=bool(stationary),
            prop_decrease=prop_val,
        )

        final_wav = denoised_wav
        prep_line = "XTTS-v2 Prep:   Skipped (kept native sample rate)"
        if prepare_for_xtts:
            final_wav = run_dir / "cleaned_xtts_22k_mono.wav"
            prep_meta = prepare_reference_audio(
                input_path=denoised_wav,
                output_path=final_wav,
                target_sr=22050,
                trim_silence=True,
                top_db=30.0,
                target_peak=0.95,
            )
            prep_line = (
                f"XTTS-v2 Prep:   22,050 Hz mono PCM-16 "
                f"(trimmed {prep_meta['orig_duration_sec']:.2f} s -> {prep_meta['duration_sec']:.2f} s, "
                f"peak={prep_meta['peak_amplitude']:.4f})"
            )

        compare_denoised(
            raw_path=input_path,
            denoised_path=final_wav,
            output_plot_path=comparison_png,
            labels=("Original Audio", "Cleaned Audio"),
            title="Original vs. Cleaned — Mel-Spectrogram Comparison",
        )
    except (ValueError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc

    before = meta["before"]
    after = meta["after"]
    rms_change = (
        f"{meta['rms_change_db']:+.2f} dB"
        if meta["rms_change_db"] is not None
        else "N/A (silent signal)"
    )

    summary = "\n".join(
        [
            f"Mode:           {meta['noise_source']} (prop_decrease={meta['prop_decrease']:.2f})",
            f"Sample Rate:    {meta['orig_sr']} Hz -> {meta['sample_rate_hz']} Hz",
            f"Before:         duration={before['duration_sec']:.2f} s, peak={before['peak_amplitude']:.4f}, rms={before['rms_amplitude']:.4f}",
            f"After Denoise:  duration={after['duration_sec']:.2f} s, peak={after['peak_amplitude']:.4f}, rms={after['rms_amplitude']:.4f}",
            f"RMS Change:     {rms_change}",
            prep_line,
        ]
    )

    return str(final_wav), str(comparison_png), summary


def process_compare_tab(
    ref_audio_path,
    clone_audio_path,
    ref_label="Reference Voice",
    clone_label="Cloned Voice",
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Compare two clips on a shared 16 kHz / 80-Mel / [-80, 0] dB scale."""
    ref_path = _require_audio_path(ref_audio_path, "Reference audio (Clip A)")
    clone_path = _require_audio_path(clone_audio_path, "Second / cloned audio (Clip B)")

    label_a = (ref_label or "").strip() or "Reference Voice"
    label_b = (clone_label or "").strip() or "Cloned Voice"

    run_dir = _make_run_dir(output_dir, "compare")
    comparison_png = run_dir / "mel_comparison.png"

    try:
        report = compare_audio_clips(
            reference_path=ref_path,
            cloned_path=clone_path,
            output_plot_path=comparison_png,
            target_sr=16000,
            labels=(label_a, label_b),
            title=f"{label_a} vs. {label_b} — Mel-Spectrogram Comparison",
        )
    except (ValueError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc

    ref = report["reference"]
    clone = report["cloned"]
    rms_ratio = (
        f"{report['rms_ratio']:.2f}x"
        if report["rms_ratio"] is not None
        else "N/A (silent reference)"
    )

    summary = "\n".join(
        [
            f"Shared Comparison Sample Rate: {report['target_sr']} Hz",
            f"{label_a}: orig_sr={ref['orig_sr']} Hz, duration={ref['duration_sec']:.2f} s, peak={ref['peak_amplitude']:.4f}, rms={ref['rms_amplitude']:.4f}, mel={ref['mel_shape']}",
            f"{label_b}: orig_sr={clone['orig_sr']} Hz, duration={clone['duration_sec']:.2f} s, peak={clone['peak_amplitude']:.4f}, rms={clone['rms_amplitude']:.4f}, mel={clone['mel_shape']}",
            f"Duration Ratio (B / A): {report['duration_ratio']:.2f}x",
            f"RMS Ratio (B / A):      {rms_ratio}",
        ]
    )

    return str(comparison_png), summary


def process_inspect_tab(
    audio_path,
    n_fft=1024,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Generate waveform, linear STFT spectrogram, Mel-spectrogram, and audio stats."""
    input_path = _require_audio_path(audio_path, "Audio file")

    try:
        fft_size = int(n_fft)
    except (TypeError, ValueError) as exc:
        raise gr.Error("n_fft must be a positive integer.") from exc

    if fft_size <= 0:
        raise gr.Error("n_fft must be a positive integer.")

    hop_length = 256
    run_dir = _make_run_dir(output_dir, "inspect")
    waveform_png = run_dir / "waveform.png"
    stft_png = run_dir / "stft_linear.png"
    mel_png = run_dir / "mel_spectrogram.png"

    try:
        y, sr = load_audio(input_path)
        stats = compute_audio_stats(y, sr)
        plot_waveform(y, sr, waveform_png)

        S_db = compute_stft_db(y, sr, n_fft=fft_size, hop_length=hop_length)
        plot_stft_spectrogram(
            S_db,
            sr=sr,
            hop_length=hop_length,
            output_path=stft_png,
            title=f"Linear STFT Spectrogram (n_fft={fft_size}, hop_length={hop_length})",
        )

        mel_db = compute_mel_db(
            y,
            sr=sr,
            n_fft=fft_size,
            hop_length=hop_length,
            n_mels=80,
            fmax=sr / 2,
        )
        plot_mel_spectrogram(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            output_path=mel_png,
            fmax=sr / 2,
            title=f"Mel-Spectrogram (n_mels=80, n_fft={fft_size})",
        )
    except (ValueError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc

    summary = "\n".join(
        [
            f"File:                  {input_path.name}",
            f"Sample Rate:           {stats['sample_rate_hz']} Hz (Nyquist: {stats['nyquist_hz']:.1f} Hz)",
            f"Samples:               {stats['num_samples']}",
            f"Duration:              {stats['duration_sec']:.2f} s",
            f"Peak / RMS Amplitude:  {stats['peak_amplitude']:.4f} / {stats['rms_amplitude']:.4f}",
            f"STFT Shape / Spacing:  {S_db.shape} ({sr / fft_size:.2f} Hz per bin)",
            f"Mel Shape:             {mel_db.shape}",
        ]
    )

    return str(waveform_png), str(stft_png), str(mel_png), summary


def build_app():
    """Build and return the Gradio Blocks UI for the local audio studio."""
    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            "# Voice Cloning & Speech Synthesis Studio\n"
            "Local DSP studio wrapping Weeks 1–3 tools (noise cleanup, reference prep, "
            "waveform/STFT/Mel inspection, and side-by-side voice comparison).\n\n"
            "> **Responsible AI Notice:** Only process or clone voices that you own or have "
            "explicit permission to use. GPU zero-shot XTTS-v2 cloning runs in "
            "`notebooks/week2_xtts_mvp.ipynb` on Google Colab (T4 GPU) — drop downloaded "
            "cloned WAVs into **Compare Two Voices** below."
        )

        with gr.Tab("Denoise & Prepare Reference"):
            with gr.Row():
                with gr.Column():
                    denoise_in = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Input Audio",
                    )
                    prop_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.8,
                        step=0.05,
                        label="Noise Reduction Strength (prop_decrease)",
                    )
                    stationary_chk = gr.Checkbox(
                        value=True,
                        label="Stationary mode (auto-detects quiet room noise; falls back to adaptive)",
                    )
                    prep_chk = gr.Checkbox(
                        value=False,
                        label="Also prepare for XTTS-v2 (22,050 Hz mono, trim silence, peak normalize)",
                    )
                    denoise_btn = gr.Button("Run Noise Cleanup", variant="primary")
                with gr.Column():
                    denoise_audio_out = gr.Audio(
                        type="filepath",
                        interactive=False,
                        label="Cleaned Audio",
                    )
                    denoise_summary = gr.Textbox(
                        label="Cleanup Summary",
                        lines=7,
                        interactive=False,
                    )
            denoise_plot = gr.Image(
                type="filepath",
                interactive=False,
                label="Before vs. After Mel-Spectrogram",
            )

            denoise_btn.click(
                fn=lambda a, p, s, x: process_denoise_tab(a, p, s, x),
                inputs=[denoise_in, prop_slider, stationary_chk, prep_chk],
                outputs=[denoise_audio_out, denoise_plot, denoise_summary],
            )

        with gr.Tab("Compare Two Voices"):
            with gr.Row():
                with gr.Column():
                    cmp_ref = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Clip A (Reference Voice)",
                    )
                    cmp_ref_label = gr.Textbox(
                        value="Reference Voice",
                        label="Clip A Label",
                    )
                with gr.Column():
                    cmp_clone = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Clip B (Cloned or Second Voice)",
                    )
                    cmp_clone_label = gr.Textbox(
                        value="Cloned Voice",
                        label="Clip B Label",
                    )
            cmp_btn = gr.Button("Compare Voices", variant="primary")
            cmp_plot = gr.Image(
                type="filepath",
                interactive=False,
                label="Shared-Scale Mel-Spectrogram Comparison",
            )
            cmp_summary = gr.Textbox(
                label="Comparison Metrics",
                lines=6,
                interactive=False,
            )

            cmp_btn.click(
                fn=lambda a, b, la, lb: process_compare_tab(a, b, la, lb),
                inputs=[cmp_ref, cmp_clone, cmp_ref_label, cmp_clone_label],
                outputs=[cmp_plot, cmp_summary],
            )

        with gr.Tab("Inspect Single Clip"):
            with gr.Row():
                inspect_in = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Input Audio",
                )
                inspect_nfft = gr.Dropdown(
                    choices=[512, 1024, 4096],
                    value=1024,
                    label="STFT Window Size (n_fft)",
                )
            inspect_btn = gr.Button("Inspect Audio", variant="primary")
            inspect_summary = gr.Textbox(
                label="Audio Stats",
                lines=7,
                interactive=False,
            )
            inspect_wave = gr.Image(
                type="filepath",
                interactive=False,
                label="Waveform",
            )
            with gr.Row():
                inspect_stft = gr.Image(
                    type="filepath",
                    interactive=False,
                    label="Linear STFT Spectrogram",
                )
                inspect_mel = gr.Image(
                    type="filepath",
                    interactive=False,
                    label="Mel-Spectrogram",
                )

            inspect_btn.click(
                fn=lambda a, n: process_inspect_tab(a, n),
                inputs=[inspect_in, inspect_nfft],
                outputs=[inspect_wave, inspect_stft, inspect_mel, inspect_summary],
            )

    return demo


def main():
    demo = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)


if __name__ == "__main__":
    main()
