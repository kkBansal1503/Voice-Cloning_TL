
import os
import sys
import subprocess
import tempfile

import gradio as gr
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


BACKEND_PYTHON = "/content/openvoice-env/bin/python"
BACKEND_SCRIPT = "/content/Voice-Cloning_TL/voice_studio/generate_voice.py"


def get_audio_stats(audio):
    return {
        "Duration (seconds)": round(len(audio) / 16000, 2),
        "Sample Rate (Hz)": 16000,
        "RMS Level": round(float(np.sqrt(np.mean(audio ** 2))), 5),
        "Peak Amplitude": round(float(np.max(np.abs(audio))), 5)
    }


def load_history(selected, history):
    if not selected or not history:
        return None, None

    for item in history:
        if item["label"] == selected:
            return item["path"], item["path"]

    return None, None


def generate_voice(reference_audio, text, history, progress=gr.Progress()):

    if not reference_audio:
        raise gr.Error("Please upload a reference audio file.")

    if not os.path.isfile(reference_audio):
        raise gr.Error("The uploaded audio file could not be found.")

    if not text or not text.strip():
        raise gr.Error("Please enter some text.")

    text = text.strip()

    if len(text) > 1000:
        raise gr.Error("Please keep the text under 1000 characters.")

    if not os.path.isfile(BACKEND_PYTHON):
        raise gr.Error("Backend Python environment was not found.")

    if not os.path.isfile(BACKEND_SCRIPT):
        raise gr.Error("Backend script was not found.")

    try:
        audio, _ = librosa.load(
            reference_audio,
            sr=16000,
            mono=True
        )

        if len(audio) == 0:
            raise gr.Error("The uploaded audio is empty.")

        duration = len(audio) / 16000

        if duration < 3:
            raise gr.Error("Reference audio must be at least 3 seconds long.")

        if duration > 60:
            raise gr.Error("Reference audio must be under 60 seconds.")

        if np.max(np.abs(audio)) < 0.001:
            raise gr.Error("The uploaded audio appears to be silent.")

    except gr.Error:
        raise

    except Exception as error:
        raise gr.Error(f"Could not read the audio file: {error}")

    if history is None:
        history = []

    output_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )
    output_path = output_file.name
    output_file.close()

    cleaned_reference_path = os.path.splitext(output_path)[0] + "_reference.wav"

    try:
        progress(0.15, desc="Preparing reference audio...")

        result = subprocess.run(
            [
                BACKEND_PYTHON,
                BACKEND_SCRIPT,
                reference_audio,
                text,
                output_path
            ],
            capture_output=True,
            text=True,
            timeout=600
        )

        print("\nBackend output:")
        print(result.stdout)

        if result.stderr:
            print("\nBackend errors:")
            print(result.stderr)

        if result.returncode != 0:
            error_message = result.stderr[-1500:] or result.stdout[-1500:]
            raise gr.Error(f"Voice generation failed:\n{error_message}")

        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise gr.Error("Generated audio file was not created.")

        if not os.path.isfile(cleaned_reference_path):
            raise gr.Error("Noise-reduced reference audio was not created.")

        progress(0.85, desc="Analyzing audio...")

        original, _ = librosa.load(
            reference_audio,
            sr=16000,
            mono=True
        )

        generated, _ = librosa.load(
            output_path,
            sr=16000,
            mono=True
        )

        stats = {
            "Original Audio": get_audio_stats(original),
            "Generated Audio": get_audio_stats(generated)
        }

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

        audio_items = [
            (axes[0], original, "Original Voice"),
            (axes[1], generated, "Generated Voice")
        ]

        for ax, audio_data, title in audio_items:

            mel = librosa.feature.melspectrogram(
                y=audio_data,
                sr=16000,
                n_mels=128
            )

            mel_db = librosa.power_to_db(
                mel,
                ref=np.max
            )

            librosa.display.specshow(
                mel_db,
                sr=16000,
                x_axis="time",
                y_axis="mel",
                ax=ax
            )

            ax.set_title(title)

        plt.tight_layout()

        label = f"Generation {len(history) + 1}"

        history.append({
            "label": label,
            "path": output_path
        })

        choices = [item["label"] for item in history]

        progress(1.0, desc="Generation completed.")

        return (
            output_path,
            reference_audio,
            cleaned_reference_path,
            fig,
            stats,
            gr.update(choices=choices, value=label),
            history
        )

    except subprocess.TimeoutExpired:
        raise gr.Error("Generation took too long. Please try again.")

    except gr.Error:
        raise

    except Exception as error:
        raise gr.Error(f"Something went wrong: {error}")


custom_css = """
html, body, #root {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: 20px 3% !important;
    box-sizing: border-box !important;
}

#main-title {
    text-align: center;
    margin-bottom: 0 !important;
}

#subtitle {
    text-align: center;
    color: #94a3b8;
    margin-top: 5px !important;
}

#input-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 24px !important;
    width: 100% !important;
}

#input-row > div {
    flex: 1 1 50% !important;
    min-width: 0 !important;
}

#generate-btn {
    width: 100% !important;
    min-height: 52px !important;
    background: #087f83 !important;
    color: white !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    border: none !important;
}

#output-audio {
    width: 100% !important;
    border: 1px solid #087f83 !important;
    border-radius: 12px !important;
}

@media (max-width: 700px) {
    #input-row {
        flex-direction: column !important;
    }
}
"""


with gr.Blocks(fill_width=True) as demo:

    history_state = gr.State([])

    gr.Markdown(
        "# Voice Cloning Studio",
        elem_id="main-title"
    )

    gr.Markdown(
        "Voice generation and audio analysis studio",
        elem_id="subtitle"
    )

    with gr.Row(elem_id="input-row"):

        with gr.Column():
            reference_audio = gr.Audio(
                label="Reference Voice",
                type="filepath"
            )

        with gr.Column():
            text_input = gr.Textbox(
                label="Enter Your Text",
                placeholder="Type the text you want to generate...",
                lines=4,
                max_lines=6
            )

    generate_btn = gr.Button(
        "Generate Voice",
        elem_id="generate-btn"
    )

    output_audio = gr.Audio(
        label="Generated Voice",
        type="filepath",
        elem_id="output-audio"
    )

    with gr.Tabs():

        with gr.Tab("Reference Audio Comparison"):

            with gr.Row():

                original_preview = gr.Audio(
                    label="Original Reference",
                    type="filepath"
                )

                cleaned_preview = gr.Audio(
                    label="Noise Reduced Reference",
                    type="filepath"
                )

        with gr.Tab("Spectrograms"):

            spectrogram_output = gr.Plot(
                label="Mel Spectrogram Comparison"
            )

        with gr.Tab("Audio Statistics"):

            stats_output = gr.JSON(
                label="Audio Statistics"
            )

        with gr.Tab("Generation History"):

            history_dropdown = gr.Dropdown(
                label="Previous Generations",
                choices=[],
                interactive=True
            )

            history_audio = gr.Audio(
                label="Listen to Previous Generation",
                type="filepath"
            )

            history_download = gr.File(
                label="Download Previous Generation"
            )

    generate_btn.click(
        fn=generate_voice,
        inputs=[
            reference_audio,
            text_input,
            history_state
        ],
        outputs=[
            output_audio,
            original_preview,
            cleaned_preview,
            spectrogram_output,
            stats_output,
            history_dropdown,
            history_state
        ]
    )

    history_dropdown.change(
        fn=load_history,
        inputs=[
            history_dropdown,
            history_state
        ],
        outputs=[
            history_audio,
            history_download
        ]
    )


demo.launch(
    share=True,
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="slate",
        neutral_hue="slate"
    )
)
