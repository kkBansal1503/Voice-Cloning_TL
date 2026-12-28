import matplotlib
matplotlib.use("Agg")

import gradio as gr
import torch
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt
import numpy as np
import noisereduce as nr
import time
import tempfile

from pathlib import Path
from TTS.api import TTS
from zero_shot.evaluation import calculate_similarity


# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)
print("Loading XTTS-v2 model...")

tts = TTS(
    "tts_models/multilingual/multi-dataset/xtts_v2"
).to(device)


# Audio preprocessing
def preprocess_audio(y, sr):

    trimmed, _ = librosa.effects.trim(
        y, top_db=35
    )

    if len(trimmed) / sr < 3:

        raise gr.Error(
            "Not enough speech after silence trimming."
        )

    reduced = nr.reduce_noise(
        y=trimmed,
        sr=sr,
        stationary=False,
        prop_decrease=0.5
    )

    peak = np.max(np.abs(reduced))

    if peak > 0:

        reduced = 0.95 * reduced / peak

    return reduced


# Calculate Mel-spectrogram
def get_mel(y, sr):

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        fmax=sr / 2,
        power=2.0
    )

    return mel


# Compare original and cloned voice
def compare_spectrograms(original_path, cloned_path):

    sr = 24000

    original, _ = librosa.load(
        original_path, sr=sr
    )

    cloned, _ = librosa.load(
        cloned_path, sr=sr
    )

    original_mel = get_mel(original, sr)
    cloned_mel = get_mel(cloned, sr)

    # Common decibel reference
    ref = max(
        original_mel.max(),
        cloned_mel.max()
    )

    original_db = librosa.power_to_db(
        original_mel,
        ref=ref,
        top_db=None
    )

    cloned_db = librosa.power_to_db(
        cloned_mel,
        ref=ref,
        top_db=None
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4),
        constrained_layout=True
    )

    for ax, spec, title in zip(
        axes,
        [original_db, cloned_db],
        ["Original Voice", "Cloned Voice"]
    ):

        img = librosa.display.specshow(
            spec,
            sr=sr,
            hop_length=256,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            vmin=-80,
            vmax=0,
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Frequency (Hz)")

    max_duration = max(
        len(original), len(cloned)
    ) / sr

    for ax in axes:

        ax.set_xlim(0, max_duration)

    fig.colorbar(
        img,
        ax=axes,
        format="%+2.0f dB"
    )

    plt.close(fig)

    return fig


# Main voice cloning function
def clone_voice(
    audio,
    text,
    language,
    consent,
    clean_audio,
    temperature,
    speed
):

    # Input validation
    if not consent:

        raise gr.Error(
            "Speaker consent is required."
        )

    if audio is None:

        raise gr.Error(
            "Please upload or record reference audio."
        )

    if not text or not text.strip():

        raise gr.Error(
            "Please enter text."
        )

    # Load reference audio
    y, sr = librosa.load(
        audio, sr=24000
    )

    original_duration = len(y) / sr

    if original_duration < 3:

        raise gr.Error(
            "Please provide at least 3 seconds of audio."
        )

    if np.max(np.abs(y)) < 0.00001:

        raise gr.Error(
            "The reference recording appears silent."
        )

    # Unique folder for each generation
    folder = Path(
        tempfile.mkdtemp(prefix="voice_clone_")
    )

    reference = folder / "reference.wav"
    output = folder / "synthetic_voice.wav"

    sf.write(reference, y, sr)

    conditioning_reference = reference
    reference_duration = original_duration

    # Optional audio preprocessing
    if clean_audio:

        cleaned = preprocess_audio(y, sr)

        conditioning_reference = (
            folder / "cleaned.wav"
        )

        sf.write(
            conditioning_reference,
            cleaned,
            sr
        )

        reference_duration = len(cleaned) / sr

    # Generate cloned speech
    start = time.perf_counter()

    waveform = tts.synthesizer.tts(
        text=text.strip(),
        speaker_name=None,
        speaker_wav=str(conditioning_reference),
        language_name=language,
        temperature=float(temperature),
        speed=float(speed)
    )

    tts.synthesizer.save_wav(
        waveform,
        str(output)
    )

    elapsed = time.perf_counter() - start

    # Performance metrics
    duration = sf.info(output).duration

    if duration <= 0:

        raise gr.Error(
            "Generated audio is empty."
        )

    rtf = elapsed / duration

    # Speaker similarity evaluation
    evaluation_start = time.perf_counter()

    similarity = calculate_similarity(
        reference,
        output
    )

    evaluation_time = (
        time.perf_counter() - evaluation_start
    )

    # Spectrogram comparison
    comparison = compare_spectrograms(
        reference,
        output
    )

    preprocessing_status = (
        "Enabled" if clean_audio else "Disabled"
    )

    info = (
        f"Model: XTTS-v2\n"
        f"Device: {device.upper()}\n"
        f"Language: {language}\n"
        f"Temperature: {temperature:.2f}\n"
        f"Speaking Speed: {speed:.2f}x\n"
        f"Preprocessing: {preprocessing_status}\n"
        f"Original reference: {original_duration:.2f} s\n"
        f"Processed reference: {reference_duration:.2f} s\n"
        f"Inference time: {elapsed:.2f} s\n"
        f"Generated duration: {duration:.2f} s\n"
        f"Real-Time Factor: {rtf:.3f}\n"
        f"Speaker Similarity: {similarity:.4f}\n"
        f"Evaluation time: {evaluation_time:.2f} s"
    )

    print(info)

    return str(output), info, comparison


# Gradio interface
with gr.Blocks(
    title="Voice Cloning Studio",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown("# Voice Cloning Studio")

    gr.Markdown(
        "Generate synthetic speech using XTTS-v2 "
        "and evaluate speaker similarity using ECAPA-TDNN."
    )

    with gr.Row():

        # Input section
        with gr.Column():

            gr.Markdown("## Input Audio")

            audio = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Reference Audio"
            )

            text = gr.Textbox(
                label="Text to Generate",
                placeholder="Enter your text...",
                lines=4
            )

            language = gr.Dropdown(
                choices=["en", "hi"],
                value="en",
                label="Language"
            )

            with gr.Accordion(
                "Generation Settings",
                open=True
            ):

                temperature = gr.Slider(
                    minimum=0.2,
                    maximum=1.0,
                    value=0.65,
                    step=0.05,
                    label="Temperature"
                )

                speed = gr.Slider(
                    minimum=0.8,
                    maximum=1.2,
                    value=1.0,
                    step=0.05,
                    label="Speaking Speed"
                )

                clean_audio = gr.Checkbox(
                    label="Enable Audio Preprocessing",
                    value=False
                )

            consent = gr.Checkbox(
                label="I have permission to use this voice.",
                value=False
            )

            generate_btn = gr.Button(
                "Generate Voice",
                variant="primary"
            )

        # Output section
        with gr.Column():

            gr.Markdown("## Generated Output")

            output_audio = gr.Audio(
                label="Cloned Voice (Synthetic)",
                interactive=False
            )

            metrics = gr.Textbox(
                label="Performance Metrics",
                lines=14,
                interactive=False
            )

            comparison = gr.Plot(
                label="Mel-Spectrogram Comparison"
            )

    generate_btn.click(
        fn=clone_voice,

        inputs=[
            audio,
            text,
            language,
            consent,
            clean_audio,
            temperature,
            speed
        ],

        outputs=[
            output_audio,
            metrics,
            comparison
        ]
    )

    gr.Markdown(
        "**Responsible Use:** Use only your own voice "
        "or recordings with explicit speaker permission. "
        "Generated speech is synthetic and must not be "
        "used for deceptive impersonation."
    )


if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        share=False,
        show_error=True
    )