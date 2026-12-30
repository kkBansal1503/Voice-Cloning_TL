"""Week 3 interactive Streamlit Voice Cloning Studio web interface.

Run with:
    pip install streamlit
    streamlit run src/app_streamlit.py
"""

from pathlib import Path
import sys
import tempfile
import cv2

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st  # noqa: E402

from audio_enhance import enhance_reference_audio, evaluate_audio_quality  # noqa: E402
from audio_io import load_wav, save_wav  # noqa: E402
from cloner import CloneParams, VoiceCloner  # noqa: E402
from spectral import compute_fft, compute_log_mel_spectrogram, compute_stft, find_top_spectral_peaks, summarize_audio  # noqa: E402
from synthetic_audio import add_realistic_room_noise, generate_speaker_reference  # noqa: E402
from visualize import save_audio_analysis_dashboard  # noqa: E402


def _load_preset_wav(preset: str, tmpdir: Path, sr: int = 22050) -> Path:
    mapping = {
        "Speaker Low (122 Hz)": ("data/speaker_low.wav", lambda: generate_speaker_reference("low", sr=sr)),
        "Speaker Mid (174 Hz)": ("data/speaker_mid.wav", lambda: generate_speaker_reference("mid", sr=sr)),
        "Speaker High (242 Hz)": ("data/speaker_high.wav", lambda: generate_speaker_reference("high", sr=sr)),
        "Noisy Room Reference (8 dB SNR)": (
            "data/speaker_noisy.wav",
            lambda: add_realistic_room_noise(generate_speaker_reference("low", sr=sr), sr=sr, target_snr_db=8.0),
        ),
    }
    rel_path, generator = mapping[preset]
    existing = REPO_ROOT / rel_path
    if existing.exists():
        return existing
    return save_wav(str(tmpdir / Path(rel_path).name), generator(), sr=sr)


def main() -> None:
    st.set_page_config(page_title="Voice-Cloning_TL Studio", layout="wide")
    st.title("Voice-Cloning_TL — Interactive Voice Cloning Studio (Week 3)")
    st.caption("Upload or pick a speaker clip, enhance noisy audio, tune prosody parameters, and synthesize cloned speech.")

    with st.sidebar:
        st.header("1. Reference Speaker")
        input_mode = st.radio("Reference source", ["Built-in Speaker Preset", "Upload WAV Clip"])
        preset = st.selectbox(
            "Preset speaker",
            [
                "Speaker Low (122 Hz)",
                "Speaker Mid (174 Hz)",
                "Speaker High (242 Hz)",
                "Noisy Room Reference (8 dB SNR)",
            ],
        ) if input_mode == "Built-in Speaker Preset" else None
        uploaded = st.file_uploader("Upload reference .wav", type=["wav"]) if input_mode == "Upload WAV Clip" else None

        st.header("2. Audio Enhancement")
        denoise_ref = st.checkbox("Denoise & High-Pass Reference", value=True)
        target_rms = st.slider("Target Loudness (dBFS)", -24.0, -12.0, -18.0, 1.0)

        st.header("3. Cloning & Tuning Parameters")
        backend = st.selectbox("Cloning Backend", ["auto", "local", "xtts"])
        language = st.selectbox("Language (XTTS-v2)", ["en", "hi", "es", "fr", "de"])
        speaking_rate = st.slider("Speaking Rate", 0.75, 1.35, 1.00, 0.05)
        pitch_shift = st.slider("Pitch Shift (semitones)", -4.0, 4.0, 0.0, 0.5)
        timbre_strength = st.slider("Timbre Transfer Strength", 0.25, 0.95, 0.65, 0.05)

    text_input = st.text_area(
        "Target Text to Synthesize",
        value="Hello from Tinkering Lab IIT Roorkee voice cloning studio.",
        height=90,
    )

    if st.button("Clone Voice & Analyze", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            if input_mode == "Upload WAV Clip":
                if uploaded is None:
                    st.warning("Please upload a .wav file in the sidebar first.")
                    return
                ref_wav = tmpdir / "uploaded_ref.wav"
                ref_wav.write_bytes(uploaded.read())
            else:
                assert preset is not None
                ref_wav = _load_preset_wav(preset, tmpdir)

            out_wav = tmpdir / "cloned_output.wav"
            cloner = VoiceCloner(backend=backend, language=language)
            params = CloneParams(
                speaking_rate=speaking_rate,
                pitch_shift_semitones=pitch_shift,
                timbre_strength=timbre_strength,
                denoise_reference=denoise_ref,
                target_rms_db=target_rms,
            )

            try:
                res = cloner.clone(text=text_input, reference_wav=str(ref_wav), output_wav=str(out_wav), params=params)
            except RuntimeError as exc:
                st.error(str(exc))
                return

            ref_sig, sr = load_wav(str(ref_wav))
            if denoise_ref:
                ref_sig = enhance_reference_audio(ref_sig, sr=sr, denoise=True, target_rms_db=target_rms)
            cloned_sig, _ = load_wav(str(out_wav), target_sr=sr)
            qual = evaluate_audio_quality(cloned_sig, sr=sr)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Backend", res.backend_used)
            c2.metric("Speaker Similarity", f"{res.speaker_similarity:.3f}")
            c3.metric("Pitch (Ref -> Cloned)", f"{res.ref_profile.median_f0_hz:.0f} -> {res.cloned_profile.median_f0_hz:.0f} Hz")
            c4.metric("Output Loudness", f"{qual.rms_dbfs:.1f} dBFS")

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Reference Audio")
                st.audio(ref_wav.read_bytes(), format="audio/wav")
            with col_b:
                st.subheader("Cloned Output Audio")
                cloned_bytes = out_wav.read_bytes()
                st.audio(cloned_bytes, format="audio/wav")
                st.download_button(
                    "Download Cloned WAV",
                    data=cloned_bytes,
                    file_name="cloned_voice_week3.wav",
                    mime="audio/wav",
                )

            # Render visual spectral dashboard of the cloned output
            freqs, mag, mag_db = compute_fft(cloned_sig, sr)
            peaks = find_top_spectral_peaks(freqs, mag, k=4)
            stft_t, stft_f, stft_m = compute_stft(cloned_sig, sr)
            mel_t, _, mel_db = compute_log_mel_spectrogram(cloned_sig, sr)
            summary = summarize_audio(cloned_sig, sr)
            dash_path = save_audio_analysis_dashboard(
                output_path=str(tmpdir / "cloned_dashboard.png"),
                clip_name="cloned_output.wav",
                signal=cloned_sig,
                sr=sr,
                trim_bounds=None,
                fft_freqs=freqs,
                fft_db=mag_db,
                top_peaks_hz=peaks,
                stft_times=stft_t,
                stft_freqs=stft_f,
                stft_mag=stft_m,
                mel_times=mel_t,
                log_mel_db=mel_db,
                summary=summary,
            )
            dash_img = cv2.imread(str(dash_path))
            st.image(cv2.cvtColor(dash_img, cv2.COLOR_BGR2RGB), caption="Cloned Output Spectral Analysis", use_container_width=True)


if __name__ == "__main__":
    main()
