import argparse
from pathlib import Path
import tempfile
import uuid

import gradio as gr

from src.cloner import VoiceClonerEngine
from src.visualizer import build_comparison_plot


MAX_TEXT_CHARS = 500
RUNS_DIR = Path(tempfile.gettempdir()) / "voice_cloning_studio_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

engine: VoiceClonerEngine | None = None


def run_studio_pipeline(
    ref_audio_path: str | None,
    text: str,
    language: str,
    temperature: float,
):
    # 1. Basic input validation
    if not ref_audio_path or not Path(ref_audio_path).exists():
        raise gr.Error("Please upload or record a ~5-second reference voice sample first.")

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise gr.Error("Please enter some text to synthesize.")
    if len(cleaned_text) > MAX_TEXT_CHARS:
        raise gr.Error(
            f"Text is too long ({len(cleaned_text)} chars). Keep it under {MAX_TEXT_CHARS} characters."
        )

    run_id = uuid.uuid4().hex[:8]
    out_wav = str(RUNS_DIR / f"cloned_{run_id}.wav")
    out_png = str(RUNS_DIR / f"comparison_{run_id}.png")

    # 2. Synthesize speech + extract metrics
    try:
        metrics = engine.synthesize(
            reference_audio_path=ref_audio_path,
            text=cleaned_text,
            out_wav_path=out_wav,
            language=language,
            temperature=temperature,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Synthesis failed: {exc}") from exc

    # 3. Generate side-by-side Waveform + Log-Mel Spectrogram comparison
    try:
        plot_path, ref_dur, cln_dur = build_comparison_plot(
            ref_path=metrics["clean_ref_wav"],
            cloned_path=metrics["cloned_wav"],
            out_png=out_png,
            cosine_sim=metrics["cosine_similarity"],
        )
    except Exception as exc:
        raise gr.Error(f"Audio generated, but visualization failed: {exc}") from exc

    summary_md = (
        f"**Status:** Success (`{metrics['device'].upper()}`)  \n"
        f"**Cosine Similarity:** `{metrics['cosine_similarity']:.3f}` | "
        f"**Active Duration (Ref / Cloned):** `{ref_dur:.2f}s` / `{cln_dur:.2f}s` | "
        f"**Timing (Embed / Synth):** `{metrics['embed_time_s']:.2f}s` / `{metrics['synth_time_s']:.2f}s`"
    )
    return metrics["cloned_wav"], plot_path, summary_md


def create_app() -> gr.Blocks:
    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            "# Voice Cloning & Speech Synthesis Studio\n"
            "Upload or record a **5–10 second** clean voice clip, enter text, and compare the "
            "synthesized speech against your reference using waveforms and locked-scale Log-Mel spectrograms."
        )

        with gr.Row():
            with gr.Column(scale=1):
                ref_audio = gr.Audio(
                    label="Reference Voice Sample (~5–10s, .wav / .mp3 / mic)",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Welcome to the Voice Cloning and Speech Synthesis Studio.",
                    lines=4,
                    max_lines=6,
                )
                with gr.Row():
                    language = gr.Dropdown(
                        label="Language",
                        choices=["en", "hi", "es", "fr", "de"],
                        value="en",
                    )
                    temperature = gr.Slider(
                        label="Temperature (lower = closer to reference)",
                        minimum=0.1,
                        maximum=1.0,
                        step=0.05,
                        value=0.65,
                    )
                generate_btn = gr.Button("Clone Voice & Analyze", variant="primary")

            with gr.Column(scale=1):
                status_box = gr.Markdown("Ready. Upload a reference clip and enter text to begin.")
                cloned_audio = gr.Audio(
                    label="Synthesized Cloned Speech (24 kHz)",
                    type="filepath",
                )

        comparison_plot = gr.Image(
            label="Side-by-Side Waveform & Log-Mel Spectrogram Comparison",
            type="filepath",
        )

        generate_btn.click(
            fn=run_studio_pipeline,
            inputs=[ref_audio, text_input, language, temperature],
            outputs=[cloned_audio, comparison_plot, status_box],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the Voice Cloning Studio Web UI.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (use on Colab).")
    args = parser.parse_args()

    engine = VoiceClonerEngine(device=args.device)
    print(f"Preloading XTTS-v2 on {engine.device}...")
    engine.load()

    demo = create_app()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)