from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
import streamlit as st
import torch

st.set_page_config(page_title="Voice Cloning Studio", page_icon="🎙️")
st.title("VOICE CLONING STUDIO BY HARMAN SAINI")

LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
}

CKPT_PATH = "/mnt/c/Users/hssch/Downloads/xtts_ckpt/best_model.pth"
CFG_PATH = "/mnt/c/Users/hssch/Downloads/xtts_ckpt/config.json"


@st.cache_resource(show_spinner=True)
def load_base_model(device: str):
    from TTS.api import TTS

    return TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)


@st.cache_resource(show_spinner=True)
def load_finetuned_model(ckpt_path: str, config_path: str, device: str):
    from TTS.api import TTS

    return TTS(model_path=ckpt_path, config_path=config_path).to(device)


def clean_reference_audio(src_path: Path, out_path: Path, prop_decrease: float = 0.8) -> Path:
    y, sr = librosa.load(src_path, sr=None, mono=True)
    if y.size == 0 or np.max(np.abs(y)) == 0:
        return src_path

    # Stationary spectral gating keeps mic hum removal gentle for speaker cloning.
    cleaned = nr.reduce_noise(
        y=y,
        sr=sr,
        stationary=True,
        prop_decrease=prop_decrease,
    )
    sf.write(out_path, cleaned, sr)
    return out_path


def plot_mel_spectrogram(wav_path: Path, title: str):
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    fig, ax = plt.subplots(figsize=(6, 3))

    if y.size == 0 or np.max(np.abs(y)) == 0:
        ax.text(0.5, 0.5, "Silent / Empty Audio", ha="center", va="center")
        ax.set_title(title)
        return fig

    n_fft = min(2048, len(y))
    hop_length = max(1, n_fft // 4)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    img = librosa.display.specshow(
        mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", cmap="magma", ax=ax
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def show_mel_comparison(ref_path: Path, out_wav: Path, model_label: str):
    st.markdown(f"**Mel-Spectrogram Comparison ({model_label})**")
    c1, c2 = st.columns(2)

    fig_ref = plot_mel_spectrogram(ref_path, "Reference Voice")
    with c1:
        st.pyplot(fig_ref, use_container_width=True)
    plt.close(fig_ref)

    fig_gen = plot_mel_spectrogram(out_wav, f"Generated ({model_label})")
    with c2:
        st.pyplot(fig_gen, use_container_width=True)
    plt.close(fig_gen)


with st.sidebar:
    st.header("Model Settings")
    device = st.radio(
        "Compute Device",
        options=["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"],
        index=0,
        horizontal=True,
    )

col_left, col_right = st.columns(2)
with col_left:
    text = st.text_area(
        "1. Text to Speak",
        value="Hello! This is a voice cloning test generated directly from our studio app.",
        height=135,
    )

with col_right:
    lang_label = st.selectbox("Language", options=list(LANGUAGES.keys()), index=0)
    lang_code = LANGUAGES[lang_label]
    model_choice = st.radio(
        "2. Select Model",
        options=["Base XTTS-v2", "Fine-Tuned Model"],
        index=0,
    )

st.markdown("**3. Reference Voice**")
source_mode = st.radio(
    "Input method",
    ["Upload WAV", "Record Microphone"],
    horizontal=True,
    label_visibility="collapsed",
)

ref_path = None
if source_mode == "Upload WAV":
    uploaded_audio = st.file_uploader(
        "Upload a clean WAV clip", type=["wav"], label_visibility="collapsed"
    )
    if uploaded_audio is not None:
        ref_path = Path(f"reference_{uploaded_audio.name}")
        ref_path.write_bytes(uploaded_audio.getvalue())
else:
    recorded_audio = st.audio_input("Record your reference voice")
    if recorded_audio is not None:
        ref_path = Path("reference_recorded.wav")
        ref_path.write_bytes(recorded_audio.getvalue())

use_nr = st.checkbox("Clean background noise (noisereduce)", value=True)
nr_strength = st.slider("Noise reduction strength", 0.3, 1.0, 0.8, 0.05, disabled=not use_nr)

if ref_path is not None:
    active_ref_path = ref_path
    if use_nr:
        cleaned_path = Path("reference_cleaned.wav")
        active_ref_path = clean_reference_audio(ref_path, cleaned_path, prop_decrease=nr_strength)
    st.audio(str(active_ref_path), format="audio/wav")
else:
    active_ref_path = None

st.info(
    "**Responsible AI Notice:** Only clone voices you own or have explicit permission to use. "
    "Disclose generated audio as AI-generated."
)
consent_ok = st.checkbox(
    "I confirm I have consent to clone this reference voice and will disclose it as AI-generated.",
    value=False,
)

if st.button("Generate Cloned Audio", type="primary", use_container_width=True, disabled=not consent_ok):
    if not text.strip():
        st.warning("Please enter some text to speak.")
    elif active_ref_path is None:
        st.warning("Please upload or record a reference WAV file first.")
    elif model_choice == "Base XTTS-v2":
        with st.spinner("Generating with Base XTTS-v2..."):
            model = load_base_model(device)
            out_wav = Path("out_base.wav")
            model.tts_to_file(
                text=text.strip(),
                speaker_wav=str(active_ref_path),
                language=lang_code,
                file_path=str(out_wav),
            )
            st.audio(str(out_wav), format="audio/wav")
            show_mel_comparison(active_ref_path, out_wav, "Base XTTS-v2")
            st.download_button(
                "Download Base WAV",
                data=out_wav.read_bytes(),
                file_name="xtts_base_clone.wav",
                mime="audio/wav",
                use_container_width=True,
            )
    else:
        ckpt_file = Path(CKPT_PATH)
        cfg_file = Path(CFG_PATH)
        if not ckpt_file.exists() or not cfg_file.exists():
            st.error("Checkpoint or config.json was not found in /mnt/c/Users/hssch/Downloads/xtts_ckpt/.")
        else:
            with st.spinner("Generating with Fine-Tuned checkpoint..."):
                model = load_finetuned_model(CKPT_PATH, CFG_PATH, device)
                out_wav = Path("out_finetuned.wav")
                model.tts_to_file(
                    text=text.strip(),
                    speaker_wav=str(active_ref_path),
                    language=lang_code,
                    file_path=str(out_wav),
                )
                st.audio(str(out_wav), format="audio/wav")
                show_mel_comparison(active_ref_path, out_wav, "Fine-Tuned Model")
                st.download_button(
                    "Download Fine-Tuned WAV",
                    data=out_wav.read_bytes(),
                    file_name="xtts_finetuned_clone.wav",
                    mime="audio/wav",
                    use_container_width=True,
                )