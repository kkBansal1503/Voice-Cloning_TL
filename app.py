import os
import tempfile

import gradio as gr
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

os.environ["COQUI_TOS_AGREED"] = "1"  # XTTS licence: non-commercial use
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)


def spectrogram(path, title):
    y, sr = librosa.load(path, sr=None)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    fig, ax = plt.subplots(figsize=(6, 4))
    librosa.display.specshow(librosa.power_to_db(mel, ref=np.max),
                             sr=sr, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    plt.close(fig)
    return fig


def watermark(path):
    y, sr = sf.read(path)
    t = np.arange(int(0.2 * sr)) / sr
    beep = 0.2 * np.sin(2 * np.pi * 1000 * t)
    with sf.SoundFile(path, "w", samplerate=sr, channels=1) as f:
        f.comment = "AI-generated voice (Voice Cloning Studio)"
        f.write(np.concatenate([beep, y, beep]))


def clone(reference, text, consent):
    if not consent:
        raise gr.Error("Please confirm you have permission to use this voice.")
    if not reference or not text.strip():
        raise gr.Error("Add a voice sample and some text.")

    folder = tempfile.mkdtemp()
    clean_path = os.path.join(folder, "clean.wav")
    output_path = os.path.join(folder, "cloned.wav")

    y, sr = librosa.load(reference, sr=None)
    sf.write(clean_path, nr.reduce_noise(y=y, sr=sr), sr)

    tts.tts_to_file(text=text, speaker_wav=clean_path,
                    language="en", file_path=output_path)

    watermark(output_path)

    return (output_path,
            spectrogram(reference, "Original"),
            spectrogram(output_path, "Cloned"))


with gr.Blocks(title="Voice Cloning Studio") as demo:
    gr.Markdown("# Voice Cloning Studio")
    reference = gr.Audio(sources=["upload", "microphone"], type="filepath",
                         label="Voice sample (5-10 seconds)")
    text = gr.Textbox(label="Text to speak (English)", lines=3)
    consent = gr.Checkbox(label="This is my voice, or I have permission to use it")
    button = gr.Button("Clone voice", variant="primary")
    output = gr.Audio(label="Cloned speech", type="filepath")
    with gr.Row():
        original_plot = gr.Plot(label="Original")
        cloned_plot = gr.Plot(label="Cloned")

    button.click(clone, [reference, text, consent],
                 [output, original_plot, cloned_plot])

demo.launch(share=True)