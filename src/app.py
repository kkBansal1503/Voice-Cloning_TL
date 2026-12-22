from text_to_speech import clone_voice
import gradio as gr
import librosa
import librosa.display
import matplotlib.pyplot as plt

def Output(ref_audio_path, text):
    sr, speech = clone_voice(text, ref_audio_path)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    # plot waveform on axes[0] and log_mel_spectrogram on axes[1]
    librosa.display.waveshow(speech, sr=sr, alpha=0.5, ax=axes[0])
    axes[0].set_title("Waveform (Generated)")
    mel_spectrogram = librosa.feature.melspectrogram(y=speech, sr=sr, n_fft=2048, hop_length=512, n_mels=40)
    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)
    img2 = librosa.display.specshow(
        log_mel_spectrogram,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        ax=axes[1],
    )
    fig.colorbar(img2, ax=axes[1], format="%+2.f")
    axes[1].set_title("Mel-Spectrogram (dB)")
    plt.tight_layout()
    return (sr, speech), fig

demo = gr.Interface(
    fn=Output,
    inputs=[
        gr.Audio(type="filepath", label="Reference Voice (.wav)"),
        gr.Textbox(label="Target Text"),
    ],
    outputs=[
        gr.Audio(label="Cloned Speech"),
        gr.Plot(label="Waveform & Mel-Spectrogram"),
    ],
    title="Voice Cloning Studio",
)

demo.launch()