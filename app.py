"""Streamlit web application for Voice Cloning & Speech Synthesis Studio."""

from __future__ import annotations

import logging
from typing import Any

import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from config.settings import (
    BACKEND_CHOICES,
    BACKEND_LABELS,
    BACKEND_MODES,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_TOP_DB,
    GTTS_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
    get_sample_rate_for_backend,
    get_settings,
)
from src.audio_utils import (
    AudioProcessingError,
    ProvenanceMetadata,
    bytes_to_mono_wav,
    clean_audio,
    compute_mel_db,
    export_wav_with_provenance,
    is_denoise_available,
    wav_bytes_from_array,
)
from src.tts_engine import (
    WINDOWS_FFMPEG_GUIDANCE,
    BackendUnavailableError,
    InvalidInputError,
    SynthesisFailedError,
    TTSEngineError,
    VoiceCloneEngine,
    check_torch_cuda_status,
    get_ffmpeg_dll_status,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Must be the first Streamlit command in the script.
st.set_page_config(
    page_title="Voice Cloning Studio",
    page_icon="🎙️",
    layout="wide",
)

_RESULT_KEY = "studio_result"


def _apply_custom_styles() -> None:
    """Apply lightweight CSS polish using Streamlit-safe styling."""
    st.markdown(
        """
        <style>
        .studio-hero {
            padding: 1.15rem 1.4rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.08), rgba(168, 85, 247, 0.08));
            margin-bottom: 1.1rem;
        }
        .studio-hero h1 {
            margin: 0;
            font-size: 1.95rem;
        }
        .mode-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.25rem;
            margin-bottom: 0.5rem;
        }
        .badge-clone { background: rgba(16, 185, 129, 0.16); color: #059669; }
        .badge-tts   { background: rgba(245, 158, 11, 0.18); color: #b45309; }
        .badge-demo  { background: rgba(99, 102, 241, 0.16); color: #4f46e5; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_engine(backend: str, model_name: str, remote_url: str) -> VoiceCloneEngine:
    """Cache the synthesis engine keyed strictly by backend, model, and remote URL.

    Never caches individual user audio recordings globally.
    """
    return VoiceCloneEngine(
        backend=backend,
        model_name=model_name,
        remote_url=remote_url,
    )


def _render_mode_badge(backend: str) -> None:
    """Display an unambiguous badge indicating cloning vs TTS vs demo passthrough."""
    mode = BACKEND_MODES.get(backend, "")
    if mode == "voice_cloning":
        css_class = "badge-clone"
        label = "Genuine Voice Cloning Mode"
    elif mode == "standard_tts":
        css_class = "badge-tts"
        label = "Standard TTS — NOT Voice Cloning"
    else:
        css_class = "badge-demo"
        label = "Demo Passthrough — Smoke Test Only"

    st.markdown(
        f'<span class="mode-badge {css_class}">{label}</span>',
        unsafe_allow_html=True,
    )


def _plot_mel_spectrogram(y: np.ndarray, sr: int, title: str) -> plt.Figure:
    """Create a labeled Librosa Mel-spectrogram figure using the magma colormap."""
    mel_db = compute_mel_db(
        y,
        sr,
        n_fft=DEFAULT_N_FFT,
        hop_length=DEFAULT_HOP_LENGTH,
        n_mels=DEFAULT_N_MELS,
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=DEFAULT_HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.set_label("Power (dB)")
    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    return fig


def _render_comparison(result: dict[str, Any]) -> None:
    """Render side-by-side comparison of reference and generated audio."""
    st.divider()
    st.subheader("Side-by-Side Audio & Spectral Comparison")

    ref_audio: np.ndarray = result["reference_audio"]
    gen_audio: np.ndarray = result["generated_audio"]
    ref_sr: int = result["reference_sr"]
    gen_sr: int = result["generated_sr"]
    ref_duration: float = result["reference_duration"]
    gen_duration: float = result["generated_duration"]
    backend_used: str = result["backend"]
    source_mode: str = result["source_mode"]
    warnings_list: list[str] = result.get("warnings", [])

    for warning_text in warnings_list:
        st.info(warning_text)

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("### Original (Cleaned) Reference")
        st.caption(f"Source mode: **{source_mode}**")
        m1, m2 = st.columns(2)
        m1.metric("Duration", f"{ref_duration:.2f} s")
        m2.metric("Sample Rate", f"{ref_sr} Hz")

        ref_wav_bytes = result["reference_wav_bytes"]
        st.audio(ref_wav_bytes, format="audio/wav")
        st.download_button(
            label="Download Cleaned Reference (WAV)",
            data=ref_wav_bytes,
            file_name="reference_cleaned.wav",
            mime="audio/wav",
            width="stretch",
            key="download_ref_wav",
        )

        ref_fig = _plot_mel_spectrogram(ref_audio, ref_sr, "Reference Mel-Spectrogram")
        try:
            st.pyplot(ref_fig, width="stretch")
        finally:
            plt.close(ref_fig)

    with col_right:
        st.markdown("### Generated Voice")
        _render_mode_badge(backend_used)
        m1, m2, m3 = st.columns(3)
        m1.metric("Duration", f"{gen_duration:.2f} s")
        m2.metric("Sample Rate", f"{gen_sr} Hz")
        m3.metric("Backend", backend_used)

        gen_wav_bytes = result["generated_wav_bytes"]
        st.audio(gen_wav_bytes, format="audio/wav")
        st.download_button(
            label="Download Generated Audio (WAV)",
            data=gen_wav_bytes,
            file_name=f"generated_{backend_used}.wav",
            mime="audio/wav",
            width="stretch",
            key="download_gen_wav",
        )

        gen_fig = _plot_mel_spectrogram(
            gen_audio, gen_sr, f"Generated Mel-Spectrogram ({backend_used})"
        )
        try:
            st.pyplot(gen_fig, width="stretch")
        finally:
            plt.close(gen_fig)


def _display_friendly_error(exc: Exception) -> None:
    """Display an actionable, polite error without leaking raw stack traces."""
    message = str(exc)
    if isinstance(exc, AudioProcessingError):
        st.error(f"Audio processing error: {message}")
    elif isinstance(exc, InvalidInputError):
        st.error(f"Invalid input: {message}")
    elif isinstance(exc, (BackendUnavailableError, SynthesisFailedError, TTSEngineError)):
        st.error(message)
        if any(tok in message.lower() for tok in ("torchcodec", "ffmpeg", "dll")):
            with st.expander("Windows FFmpeg / TorchCodec Setup Guide", expanded=True):
                st.code(WINDOWS_FFMPEG_GUIDANCE, language="text")
    else:
        logger.exception("Unexpected error during synthesis workflow")
        st.error(
            "An unexpected error occurred while processing your audio. "
            "Please check the terminal logs for diagnostic details and try again."
        )


def _completion_message(backend: str) -> str:
    """Return a concise completion banner tailored to the selected backend."""
    if backend in ("xtts_local", "remote_api"):
        return "Cloned voice generated."
    if backend == "gtts_fallback":
        return "Speech generated."
    return "Demo audio ready."


def main() -> None:
    """Render the Voice Cloning & Speech Synthesis Studio Streamlit interface."""
    _apply_custom_styles()
    settings = get_settings(create_dirs=True)

    st.markdown(
        """
        <div class="studio-hero">
            <h1>🎙️ Voice Cloning &amp; Speech Synthesis Studio</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Sidebar: Backend, Audio Processing, Provenance & Runtime Status
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Engine & DSP Settings")

        default_index = (
            BACKEND_CHOICES.index(settings.backend)
            if settings.backend in BACKEND_CHOICES
            else 0
        )
        selected_backend = st.selectbox(
            "Synthesis Backend",
            options=list(BACKEND_CHOICES),
            index=default_index,
            format_func=lambda b: BACKEND_LABELS.get(b, b),
            help="The studio never silently switches backends if the selected backend fails.",
        )
        _render_mode_badge(selected_backend)

        target_sr = get_sample_rate_for_backend(selected_backend)
        st.caption(f"Target working sample rate: **{target_sr} Hz**")

        model_name = settings.xtts_model_name
        remote_url = settings.remote_api_url

        if selected_backend == "xtts_local":
            model_name = st.text_input(
                "XTTS Model Name",
                value=settings.xtts_model_name,
                help="Downloaded lazily on first synthesis — not during app startup.",
            ).strip()
        elif selected_backend == "remote_api":
            remote_url = st.text_input(
                "Remote API Endpoint URL",
                value=settings.remote_api_url,
                placeholder="https://your-service.example/synthesize",
                help="Reference audio, text, and language will be sent over HTTP POST to this URL.",
            ).strip()
            st.warning(
                "Remote API mode transmits your reference audio and text to the configured "
                "endpoint. Use only trusted services you are authorized to send audio to."
            )
        elif selected_backend == "gtts_fallback":
            st.warning(
                "gTTS generates **ordinary text-to-speech**, NOT voice cloning. "
                "The output will use a generic Google TTS voice."
            )
        elif selected_backend == "demo_passthrough":
            st.info(
                "Demo passthrough echoes a safe copy of your cleaned reference audio "
                "for offline smoke testing. It does **not** synthesize new speech."
            )

        st.divider()
        st.subheader("Audio Preprocessing")
        enable_denoise = st.checkbox(
            "Enable noise reduction (noisereduce)",
            value=is_denoise_available(),
            help="Applies stationary noise reduction when `noisereduce` is installed.",
        )
        if enable_denoise and not is_denoise_available():
            st.caption("`noisereduce` is not installed; denoising will be skipped safely.")

        enable_trim = st.checkbox(
            "Trim leading/trailing silence",
            value=True,
            help="Uses Librosa silence trimming with a non-empty safety guard.",
        )
        top_db = st.slider(
            "Silence trim threshold (top_db)",
            min_value=10,
            max_value=60,
            value=DEFAULT_TOP_DB,
            step=1,
            disabled=not enable_trim,
        )

        st.divider()
        st.subheader("Provenance Options")
        embed_metadata = st.checkbox(
            "Embed WAV provenance metadata",
            value=settings.provenance_enabled,
            help="Adds informational RIFF/INFO metadata while preserving PCM_16 playback. Not tamper-proof.",
        )
        apply_watermark = st.checkbox(
            "Apply optional subtle acoustic tag",
            value=False,
            help="Adds a quiet high-frequency tag to the generated copy only (educational; not tamper-proof).",
        )

        st.divider()
        with st.expander("Runtime Diagnostics", expanded=False):
            cuda_info = check_torch_cuda_status()
            dll_ok, dll_msg = get_ffmpeg_dll_status()
            st.write(f"- PyTorch installed: `{cuda_info['torch_installed']}`")
            st.write(f"- PyTorch version: `{cuda_info['torch_version'] or 'N/A'}`")
            st.write(f"- CUDA available: `{cuda_info['cuda_available']}`")
            if cuda_info["cuda_available"]:
                st.write(f"- GPU: `{cuda_info['device_name']}`")
            st.write(f"- noisereduce installed: `{is_denoise_available()}`")
            st.write(f"- FFmpeg DLL status: `{dll_msg}` (active=`{dll_ok}`)")

    # ------------------------------------------------------------------
    # Main Input Panel: Strict Two-Option Reference Source & Text Script
    # ------------------------------------------------------------------
    left_panel, right_panel = st.columns([1.05, 1.0], gap="large")

    with left_panel:
        st.subheader("1. Reference Audio")
        # STRICT TWO-OPTION SELECTOR — no default WAV or sample audio buttons.
        source_mode = st.radio(
            "Reference Audio Source",
            ["Recorded mic", "Uploaded file"],
            horizontal=True,
        )

        active_audio_bytes: bytes | None = None
        if source_mode == "Recorded mic":
            mic_audio = st.audio_input(
                "Record a short, clear reference clip using your microphone",
                key="ref_mic_input",
            )
            if mic_audio is not None:
                active_audio_bytes = mic_audio.getvalue()
                st.success(f"Microphone clip captured ({len(active_audio_bytes):,} bytes).")
            else:
                st.warning(
                    "No microphone recording captured yet. Record audio above to continue. "
                    "(Uploaded files are completely ignored in Recorded mic mode.)"
                )
        else:
            uploaded_file = st.file_uploader(
                "Upload a reference audio file (WAV, MP3, or OGG)",
                type=["wav", "mp3", "ogg"],
                key="ref_file_uploader",
            )
            if uploaded_file is not None:
                active_audio_bytes = uploaded_file.getvalue()
                st.success(
                    f"Loaded `{uploaded_file.name}` ({len(active_audio_bytes):,} bytes)."
                )
            else:
                st.warning(
                    "No audio file uploaded yet. Upload a WAV, MP3, or OGG file to continue. "
                    "(Microphone recordings are completely ignored in Uploaded file mode.)"
                )

    with right_panel:
        st.subheader("2. Speech Script & Language")
        text_prompt = st.text_area(
            "Text to synthesize",
            value="",
            height=130,
            placeholder="Type the sentence you would like to synthesize...",
        )

        language_options = (
            list(GTTS_SUPPORTED_LANGUAGES.keys())
            if selected_backend == "gtts_fallback"
            else list(SUPPORTED_LANGUAGES.keys())
        )
        selected_language = st.selectbox(
            "Language",
            options=language_options,
            index=0,
            help="gTTS supports English, Hindi, Spanish, French, and German.",
        )

    # ------------------------------------------------------------------
    # Consent Section
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("3. Speaker Consent")
    consent_acknowledged = st.checkbox(
        "I have consent to use this reference voice.",
        value=False,
    )

    # Enable generation only when all required inputs and consent are valid.
    remote_ready = selected_backend != "remote_api" or bool(remote_url)
    can_generate = (
        consent_acknowledged
        and active_audio_bytes is not None
        and len(active_audio_bytes) > 0
        and bool(text_prompt.strip())
        and remote_ready
    )

    generate_clicked = st.button(
        "Generate Speech",
        type="primary",
        disabled=not can_generate,
        width="stretch",
    )

    if not consent_acknowledged:
        st.caption("Acknowledge consent above to enable generation.")
    elif active_audio_bytes is None:
        st.caption(f"Provide reference audio using **{source_mode}** to enable generation.")
    elif not text_prompt.strip():
        st.caption("Enter a text prompt to enable generation.")
    elif not remote_ready:
        st.caption("Enter a Remote API endpoint URL in the sidebar to enable generation.")

    # ------------------------------------------------------------------
    # Synthesis Execution
    # ------------------------------------------------------------------
    if generate_clicked and active_audio_bytes is not None:
        with st.spinner(f"Processing reference audio and running `{selected_backend}`..."):
            try:
                ref_mono, ref_sr = bytes_to_mono_wav(active_audio_bytes, target_sr=target_sr)

                # Apply cleaning (skip silence trimming only when toggled off).
                effective_top_db = top_db if enable_trim else 200
                cleaned_ref = clean_audio(
                    ref_mono,
                    ref_sr,
                    denoise=enable_denoise,
                    top_db=effective_top_db,
                )
                ref_wav_bytes = wav_bytes_from_array(cleaned_ref, ref_sr)

                engine = get_cached_engine(selected_backend, model_name, remote_url)
                synthesis = engine.synthesize(
                    text=text_prompt.strip(),
                    reference_audio=cleaned_ref,
                    reference_sr=ref_sr,
                    language=selected_language,
                )

                metadata = ProvenanceMetadata(
                    backend=synthesis.backend,
                    note=settings.provenance_note,
                    author=settings.provenance_author,
                    language=selected_language,
                    model_name=model_name if synthesis.backend == "xtts_local" else "",
                    watermark_applied=apply_watermark,
                )
                gen_wav_bytes, provenance_summary = export_wav_with_provenance(
                    synthesis.audio,
                    synthesis.sample_rate,
                    metadata=metadata,
                    embed_metadata=embed_metadata,
                    apply_watermark=apply_watermark,
                )

                st.session_state[_RESULT_KEY] = {
                    "reference_audio": cleaned_ref,
                    "generated_audio": synthesis.audio,
                    "reference_sr": ref_sr,
                    "generated_sr": synthesis.sample_rate,
                    "reference_duration": float(cleaned_ref.size) / float(ref_sr),
                    "generated_duration": float(synthesis.audio.size) / float(synthesis.sample_rate),
                    "reference_wav_bytes": ref_wav_bytes,
                    "generated_wav_bytes": gen_wav_bytes,
                    "source_mode": source_mode,
                    "backend": synthesis.backend,
                    "mode": synthesis.mode,
                    "device": synthesis.device,
                    "language": selected_language,
                    "denoise_enabled": enable_denoise,
                    "trim_enabled": enable_trim,
                    "warnings": synthesis.warnings,
                    "provenance": provenance_summary,
                }
                st.success(_completion_message(synthesis.backend))
            except Exception as exc:
                _display_friendly_error(exc)

    # Persist and display the latest result across Streamlit reruns.
    if _RESULT_KEY in st.session_state:
        _render_comparison(st.session_state[_RESULT_KEY])


if __name__ == "__main__":
    main()