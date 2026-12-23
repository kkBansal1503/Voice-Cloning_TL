"""Interactive Gradio studio for zero-shot voice cloning and audio comparison."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
from uuid import uuid4

import gradio as gr

# Allow running directly as `python src/studio_app.py` or as `python -m src.studio_app`.
if not __package__:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from src.audio_analyzer import compare_wavs
from src.voice_cloner import SUPPORTED_LANGUAGES, VoiceCloner, XTTS_MODEL_NAME

RUNS_DIR = Path("outputs/studio_runs")


def generate_speech_and_plots(
    reference_audio,
    text,
    language="en",
    apply_denoise=False,
    cloner=None,
    runs_dir=RUNS_DIR,
):
    """Run voice cloning, generate side-by-side comparison plots, and format UI output."""
    if cloner is None:
        cloner = VoiceCloner()

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
    run_dir = Path(runs_dir) / run_id

    try:
        result = cloner.synthesize(
            text=text,
            reference_wav=reference_audio,
            out_dir=run_dir,
            language=language,
            apply_denoise=bool(apply_denoise),
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        return None, None, None, f"**Error:** {exc}"
    except Exception as exc:
        return None, None, None, f"**Error:** Unexpected error during synthesis: {exc}"

    ref_label = "Reference (Denoised)" if result["denoised"] else "Reference (Original)"
    plot_path = str(run_dir / "comparison.png")

    try:
        compare_wavs(
            result["reference_wav"],
            result["generated_wav"],
            out_path=plot_path,
            label_a=ref_label,
            label_b="Generated Speech",
        )
    except Exception as exc:
        return (
            result["reference_wav"],
            result["generated_wav"],
            None,
            f"**Warning:** Audio was generated, but plotting failed: {exc}",
        )

    ref_stats = result["ref_stats"]
    status = (
        f"**Done** using `{result['model_name']}` on **{result['device']}**.\n"
        f"- Reference clip: `{ref_stats['duration_s']}s` "
        f"(noise cleanup: **{'ON' if result['denoised'] else 'OFF'}**)\n"
        f"- Generated speech (AI-synthesized): `{result['gen_duration_s']}s`\n"
        f"- Output folder: `{run_dir}`"
    )
    return result["reference_wav"], result["generated_wav"], plot_path, status


def build_studio_app(cloner=None):
    """Build and return the Gradio Blocks web interface."""
    if cloner is None:
        cloner = VoiceCloner()

    def _on_generate(reference_audio, text, language, apply_denoise):
        return generate_speech_and_plots(
            reference_audio=reference_audio,
            text=text,
            language=language,
            apply_denoise=apply_denoise,
            cloner=cloner,
        )

    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            "# Voice Cloning & Speech Synthesis Studio\n"
            "Upload or record a short **5-10 second** reference voice clip, enter text, "
            "and compare the original vs generated waveforms and Mel-spectrograms side by side.\n\n"
            "> **Responsible Use & License Notice:** Only clone your own voice or a voice you have "
            f"explicit permission to use. This studio uses `{XTTS_MODEL_NAME}` under the Coqui "
            "Public Model License (CPML, non-commercial use)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                ref_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="1. Reference Voice (Upload or Record 5-10s)",
                )
                text_input = gr.Textbox(
                    label="2. Text to Synthesize",
                    lines=3,
                    placeholder="Type the sentence you want the cloned voice to say...",
                )
                with gr.Row():
                    lang_input = gr.Dropdown(
                        choices=SUPPORTED_LANGUAGES,
                        value="en",
                        label="Language",
                    )
                    denoise_toggle = gr.Checkbox(
                        value=False,
                        label="Apply background noise cleanup (noisereduce)",
                    )
                generate_btn = gr.Button("Generate Cloned Speech", variant="primary")
                status_box = gr.Markdown("Ready. Upload or record a reference clip and enter text.")

            with gr.Column(scale=1):
                ref_output = gr.Audio(
                    type="filepath",
                    label="Reference Audio Used (Raw or Denoised)",
                )
                gen_output = gr.Audio(
                    type="filepath",
                    label="Generated Speech (AI-Synthesized)",
                )

        plot_output = gr.Image(
            type="filepath",
            label="Original vs Generated: Waveforms & Mel-Spectrograms",
        )

        generate_btn.click(
            fn=_on_generate,
            inputs=[ref_input, text_input, lang_input, denoise_toggle],
            outputs=[ref_output, gen_output, plot_output, status_box],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch the Voice Cloning Studio Gradio app.")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    args = parser.parse_args()

    demo = build_studio_app()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

