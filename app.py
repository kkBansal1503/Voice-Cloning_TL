"""Gradio Voice Cloning & Speech Synthesis Studio (Week 3)."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import gradio as gr

from src.audio_analysis import analyze_audio, compare_speakers
from src.audio_preprocess import DEFAULT_SAMPLE_RATE, get_audio_metadata, load_audio
from src.audio_utils import validate_reference_audio
from src.noise_reduction import denoise_audio_file
from src.safety import (
    DISCLOSURE_LIMITATION_NOTE,
    add_audible_watermark,
    build_disclosure_summary,
    embed_wav_disclosure,
    require_consent,
)
from src.voice_cloning import DEFAULT_XTTS_MODEL, VoiceCloner

DEFAULT_OUTPUT_DIR = Path("outputs")
SUPPORTED_LANGUAGES = [
    ("English (en)", "en"),
    ("Hindi (hi)", "hi"),
    ("Spanish (es)", "es"),
    ("French (fr)", "fr"),
    ("German (de)", "de"),
    ("Italian (it)", "it"),
    ("Portuguese (pt)", "pt"),
    ("Japanese (ja)", "ja"),
    ("Chinese (zh-cn)", "zh-cn"),
    ("Arabic (ar)", "ar"),
]


def _make_run_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _format_audio_info(label: str, audio_path: Path) -> str:
    audio, sr = load_audio(audio_path, target_sr=DEFAULT_SAMPLE_RATE, mono=True, normalize=False)
    meta = get_audio_metadata(audio, sr)
    return (
        f"{label}: {meta['duration_sec']:.2f}s | "
        f"{meta['sample_rate']} Hz | RMS={meta['rms_energy']:.4f}"
    )


def process_reference_preview(
    reference_path: str | None,
    apply_denoise: bool = True,
    denoise_strength: float = 0.8,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[str | None, str | None, str | None, str]:
    """Validate reference audio, optionally denoise it, and plot waveform/FFT/Mel comparisons."""
    if not reference_path:
        return None, None, None, "Please upload or record a 5-10 second reference clip first."

    try:
        validation = validate_reference_audio(reference_path)
    except FileNotFoundError as exc:
        return None, None, None, str(exc)

    if not validation.valid:
        return reference_path, None, None, f"Invalid reference audio: {validation.message}"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _make_run_tag()
    orig_path = validation.path

    lines = [
        f"Status: Reference ready ({validation.message})",
        _format_audio_info("Original", orig_path),
    ]

    if apply_denoise and denoise_strength > 0.0:
        denoised_path = denoise_audio_file(
            orig_path,
            output_path=out_dir / f"{orig_path.stem}_denoised_{tag}.wav",
            prop_decrease=denoise_strength,
        )
        plot_path = compare_speakers(
            orig_path,
            denoised_path,
            output_path=out_dir / f"preview_{orig_path.stem}_{tag}.png",
            label_a="Original Reference",
            label_b=f"Denoised ({denoise_strength:.2f})",
        )
        lines.append(_format_audio_info("Denoised", denoised_path))
        lines.append("Noise reduction: applied (original preserved for comparison).")
        return str(orig_path), str(denoised_path), str(plot_path), "\n".join(lines)

    plot_path = analyze_audio(
        orig_path,
        output_path=out_dir / f"preview_{orig_path.stem}_{tag}.png",
    )
    lines.append("Noise reduction: off.")
    return str(orig_path), None, str(plot_path), "\n".join(lines)


def synthesize_studio(
    reference_path: str | None,
    text: str,
    language: str = "en",
    apply_denoise: bool = True,
    denoise_strength: float = 0.8,
    consent_confirmed: bool = False,
    apply_watermark: bool = True,
    cloner: VoiceCloner | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[str | None, str | None, str | None, str | None, str]:
    """Run consent check, noise reduction, XTTS-v2 synthesis, disclosure, and plots."""
    try:
        require_consent(consent_confirmed)
    except ValueError as exc:
        return reference_path, None, None, None, str(exc)

    if not reference_path:
        return None, None, None, None, "Please upload or record a 5-10 second reference clip."

    if not text or not text.strip():
        return reference_path, None, None, None, "Please enter target text to synthesize."

    try:
        validation = validate_reference_audio(reference_path)
    except FileNotFoundError as exc:
        return None, None, None, None, str(exc)

    if not validation.valid:
        return reference_path, None, None, None, f"Invalid reference audio: {validation.message}"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _make_run_tag()
    orig_path = validation.path
    denoised_path: Path | None = None
    active_ref = orig_path

    if apply_denoise and denoise_strength > 0.0:
        denoised_path = denoise_audio_file(
            orig_path,
            output_path=out_dir / f"{orig_path.stem}_denoised_{tag}.wav",
            prop_decrease=denoise_strength,
        )
        active_ref = denoised_path

    engine = cloner if cloner is not None else VoiceCloner(model_name=DEFAULT_XTTS_MODEL)
    output_wav = out_dir / f"cloned_{orig_path.stem}_{tag}.wav"

    try:
        result = engine.clone_voice(
            reference_audio=active_ref,
            text=text.strip(),
            output_path=output_wav,
            language=language,
            preprocess_reference=True,
        )
    except (RuntimeError, ValueError) as exc:
        error_msg = (
            f"Generation failed: {exc}\n"
            "Tip: You can still use 'Preview / Clean Reference' locally, or run "
            "'python app.py --share' in Google Colab (T4 GPU) with coqui-tts installed."
        )
        return (
            str(orig_path),
            str(denoised_path) if denoised_path else None,
            None,
            None,
            error_msg,
        )

    final_wav = result.output_path
    if apply_watermark:
        final_wav = add_audible_watermark(final_wav, position="start")

    disclosure_path = embed_wav_disclosure(
        final_wav,
        model_name=result.model_name,
        language=result.language,
        audible_watermark=apply_watermark,
        consent_confirmed=consent_confirmed,
    )

    compare_png = compare_speakers(
        orig_path,
        final_wav,
        output_path=out_dir / f"compare_{orig_path.stem}_vs_cloned_{tag}.png",
        label_a="Original Reference",
        label_b="Generated Cloned Speech",
    )

    lines = [
        "Status: Synthesis complete",
        f"Model: {result.model_name} ({result.device})",
        f"Language: {result.language}",
        _format_audio_info("Original", orig_path),
    ]
    if denoised_path is not None:
        lines.append(f"Noise reduction: enabled (strength={denoise_strength:.2f})")
    else:
        lines.append("Noise reduction: off")
    lines.append(f"Generated: {result.duration_sec:.2f}s | Inference time: {result.inference_time_sec:.2f}s")
    lines.append(build_disclosure_summary(apply_watermark, disclosure_path))
    lines.append(f"Saved WAV: {final_wav}")
    lines.append(f"Note: {DISCLOSURE_LIMITATION_NOTE}")

    return (
        str(orig_path),
        str(denoised_path) if denoised_path else None,
        str(final_wav),
        str(compare_png),
        "\n".join(lines),
    )


def build_studio_ui(cloner: VoiceCloner | None = None) -> gr.Blocks:
    """Construct the Gradio web studio layout."""
    shared_cloner = cloner if cloner is not None else VoiceCloner(model_name=DEFAULT_XTTS_MODEL)

    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            "# Voice Cloning & Speech Synthesis Studio\n"
            "Upload or record a **5–10 second** clean reference voice clip, optionally clean "
            "background noise with `noisereduce`, synthesize speech with **Coqui XTTS-v2**, and "
            "compare waveforms, FFT spectra, and Mel-spectrograms side-by-side.\n\n"
            "*Responsible-use note: Only use your own voice or recordings for which you have "
            "explicit permission.*"
        )

        with gr.Row():
            with gr.Column(scale=1):
                ref_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Reference Voice Sample (5–10s)",
                )
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    lines=3,
                    placeholder="Type the sentence you want the cloned voice to speak...",
                )
                language_input = gr.Dropdown(
                    choices=SUPPORTED_LANGUAGES,
                    value="en",
                    label="Language",
                )
                denoise_toggle = gr.Checkbox(
                    label="Enable Noise Reduction (noisereduce)",
                    value=True,
                )
                denoise_strength = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.8,
                    step=0.05,
                    label="Noise Reduction Strength",
                )
                consent_input = gr.Checkbox(
                    label="I confirm I own this voice or have explicit permission from the speaker",
                    value=False,
                )
                watermark_toggle = gr.Checkbox(
                    label="Add audible AI-generated watermark chime",
                    value=True,
                )
                with gr.Row():
                    preview_btn = gr.Button("Preview / Clean Reference")
                    generate_btn = gr.Button("Generate Cloned Speech", variant="primary")

            with gr.Column(scale=1):
                orig_audio_out = gr.Audio(
                    type="filepath",
                    label="Original Reference (Preserved)",
                    interactive=False,
                )
                denoised_audio_out = gr.Audio(
                    type="filepath",
                    label="Denoised Reference",
                    interactive=False,
                )
                cloned_audio_out = gr.Audio(
                    type="filepath",
                    label="Generated Cloned Speech (Play / Download)",
                    interactive=False,
                )
                status_out = gr.Textbox(
                    label="Status & Audio Feedback",
                    lines=6,
                    interactive=False,
                )

        plot_out = gr.Image(
            type="filepath",
            label="Side-by-Side Waveform, FFT & Mel-Spectrogram Comparison",
        )

        def _on_preview(ref: str | None, denoise: bool, strength: float):
            orig, denoised, plot, status = process_reference_preview(ref, denoise, strength)
            return orig, denoised, plot, status

        def _on_generate(
            ref: str | None,
            txt: str,
            lang: str,
            denoise: bool,
            strength: float,
            consent: bool,
            watermark: bool,
        ):
            return synthesize_studio(
                ref,
                txt,
                language=lang,
                apply_denoise=denoise,
                denoise_strength=strength,
                consent_confirmed=consent,
                apply_watermark=watermark,
                cloner=shared_cloner,
            )

        preview_btn.click(
            fn=_on_preview,
            inputs=[ref_input, denoise_toggle, denoise_strength],
            outputs=[orig_audio_out, denoised_audio_out, plot_out, status_out],
        )
        generate_btn.click(
            fn=_on_generate,
            inputs=[
                ref_input,
                text_input,
                language_input,
                denoise_toggle,
                denoise_strength,
                consent_input,
                watermark_toggle,
            ],
            outputs=[
                orig_audio_out,
                denoised_audio_out,
                cloned_audio_out,
                plot_out,
                status_out,
            ],
        )

    return demo


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the Voice Cloning Studio Gradio UI.")
    parser.add_argument("--port", type=int, default=7860, help="Local server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (useful in Colab).")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    demo = build_studio_ui()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
