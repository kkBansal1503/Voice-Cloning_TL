"""Voice Cloning Studio: upload or record a voice, type text, hear it in that voice.

Run (after `pip install -e .`):
    python week3/studio.py
then open http://127.0.0.1:7860.

Pipeline (voiceclone/service.py, shared with the HTTP API in voiceclone/api.py):
  1. Reference audio: at most 60 s is decoded; it must contain at least 3 s of speech; it is
     resampled to 16 kHz mono, optionally denoised, trimmed, cut to 15 s and set to -20 dBFS.
  2. Optional spoken consent: the speaker reads a random phrase; the recording must match the
     phrase and the voice (voiceclone/consent.py). Set VOICECLONE_REQUIRE_SPOKEN_CONSENT=1 to
     make it compulsory.
  3. XTTS-v2 speaks the text in that voice, sentence by sentence, within a time budget
     (Coqui, CPML licence: non-commercial only).
  4. The clone gets an inaudible AudioSeal watermark and metadata saying it is AI-generated.
  5. The clone is compared with the reference: Mel-spectrograms with pitch, a pitch
     histogram, and ECAPA speaker similarity shown as a low / medium / high match.
A second tab checks any audio file for the watermark.
Models load on first use, so importing this file is cheap (and testable).
"""
import os

import gradio as gr
import numpy as np

from voiceclone import service
from voiceclone.config import REF_SCALE_DIFFERENT, REF_SCALE_SAME, XTTS_LANGUAGES
from voiceclone.service import CPML_URL, MAX_TEXT_CHARS, OUTPUT_TTL_S, ROOT, RequestError, clean_old_outputs, models

__all__ = ["CPML_URL", "MAX_TEXT_CHARS", "OUTPUT_TTL_S", "clean_old_outputs", "clone", "create_app", "models"]

MAX_UPLOAD = "20mb"
REQUIRE_SPOKEN_CONSENT = os.environ.get("VOICECLONE_REQUIRE_SPOKEN_CONSENT") == "1"
EXAMPLE_TEXT = "The quick brown fox jumps over the lazy dog, and the studio hears every word."
EXAMPLES = [ROOT / "site" / "assets" / "audio" / f"{s}_reference.mp3" for s in ("clb", "rms")]


def comparison_figure(ref, out):
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from voiceclone.analysis import FMAX, FMIN, HOP, SR, mel_db, pitch
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    for i, (y, name) in enumerate([(ref, "Your reference"), (out, "Cloned speech")]):
        librosa.display.specshow(mel_db(y), sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", ax=ax[i])
        t, f0 = pitch(y)
        ax[i].plot(t, f0, color="w", lw=1.2)
        ax[i].set(title=f"{name}: Mel-spectrogram, pitch in white")
        voiced = f0[~np.isnan(f0)]
        if voiced.size:
            ax[2].hist(voiced, bins=40, range=(FMIN, FMAX), alpha=0.55, label=f"{name} (median {np.median(voiced):.0f} Hz)")
    ax[2].set(title="Pitch distribution", xlabel="F0 (Hz)", ylabel="Frames")
    ax[2].legend()
    return fig


def check_file(path):
    """Tell whether an audio file carries this studio's watermark (first 60 s are checked)."""
    try:
        r = service.detect_file(path)
    except RequestError as e:
        raise gr.Error(str(e)) from e
    if r["watermarked"]:
        verdict = f"**Watermark found** (confidence {r['confidence']:.2f}). " + (
            "The ID matches this studio." if r["studio_id_matches"] else "The ID does not match this studio.")
    else:
        verdict = f"**No watermark found** (confidence {r['confidence']:.2f})."
    return f"{verdict}\n\nMetadata comment: {r['metadata_comment'] or 'none'}"


def new_consent_phrase():
    from voiceclone.consent import new_phrase
    phrase, words = new_phrase()
    return f"**Read this aloud:** {phrase}", (phrase, words)


def clone(ref_path, text, denoise, consent, language="English", consent_audio=None, challenge=None,
          progress=gr.Progress()):  # noqa: B008  (Gradio injects progress this way)
    try:
        if not consent:
            raise RequestError("Please confirm you have the speaker's permission to clone this voice.")
        if not ref_path:
            raise RequestError("Upload or record a voice sample first.")
        text = service.check_text(text, language)
        if REQUIRE_SPOKEN_CONSENT and not consent_audio:
            raise RequestError("This studio requires spoken consent: get a phrase and record the speaker reading it.")
        if consent_audio and not challenge:
            raise RequestError("Get a consent phrase first, then record the speaker reading it.")
        progress(0.05, desc="Checking the voice sample")
        ref = service.load_reference(ref_path, denoise=denoise)
        spoken = None
        if consent_audio:
            progress(0.1, desc="Checking the spoken consent")
            spoken = service.check_consent(consent_audio, ref, *challenge)
        result = service.clone_voice(ref, text, language, progress=lambda f, d: progress(f, desc=d))
    except RequestError as e:
        raise gr.Error(str(e)) from e

    consent_line = (f"**Spoken consent:** verified (voice similarity {spoken.similarity:.2f}).\n\n" if spoken
                    else "**Spoken consent:** not checked (consent box only).\n\n")
    report = (
        f"**Voice match: {result.band}** (ECAPA similarity {result.similarity:.2f})\n\n"
        f"For scale: a real recording scores about {REF_SCALE_SAME:.2f} against its own speaker's reference, "
        f"two different people about {REF_SCALE_DIFFERENT:.2f}. "
        "A single clip can vary a lot between runs, so treat this as a rough guide.\n\n"
        + consent_line +
        f"Reference used: {len(result.reference) / 16000:.1f} s · generated {len(result.clone) / 16000:.1f} s of speech "
        f"in {result.seconds:.1f} s on {result.device}.\n\n"
        "**AI watermark:** embedded (AudioSeal), and the file is tagged as AI-generated in its metadata. "
        f"This output is covered by the [Coqui Public Model License]({CPML_URL}): non-commercial use only."
    )
    return str(result.path), report, comparison_figure(result.reference, result.clone)


def create_app():
    with gr.Blocks(title="Voice Cloning Studio", delete_cache=(OUTPUT_TTL_S, OUTPUT_TTL_S)) as demo:
        gr.Markdown(
            "# Voice Cloning Studio\n"
            "Give a 3–15 second voice sample and some text. The studio speaks the text in that voice "
            "using XTTS-v2, then shows how close the clone is to the original. Every clone carries an "
            "inaudible watermark and is tagged as AI-generated."
        )
        with gr.Tab("Clone a voice"):
            with gr.Row():
                with gr.Column():
                    ref_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Voice sample (3–15 s of speech)")
                    text_in = gr.Textbox(label=f"Text to speak (up to {MAX_TEXT_CHARS} characters)", lines=3, max_length=MAX_TEXT_CHARS)
                    denoise_in = gr.Checkbox(label="Reduce background noise (only for noisy recordings: it can remove parts of clean speech)", value=False)
                    lang_in = gr.Dropdown(list(XTTS_LANGUAGES), value="English", label="Language of the text (quality was measured for English only)")
                    consent_in = gr.Checkbox(label="I have the speaker's permission to clone this voice", value=False)
                    challenge = gr.State(None)
                    with gr.Accordion("Spoken consent" + (" (required)" if REQUIRE_SPOKEN_CONSENT else " (recommended)"),
                                      open=REQUIRE_SPOKEN_CONSENT):
                        gr.Markdown("The speaker reads a random phrase. The studio checks the words and that the voice "
                                    "matches the sample, so a voice can't be cloned with only someone else's say-so.")
                        phrase_btn = gr.Button("Get a consent phrase")
                        phrase_out = gr.Markdown()
                        consent_audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speaker reading the phrase")
                        phrase_btn.click(new_consent_phrase, outputs=[phrase_out, challenge])
                    go = gr.Button("Clone voice", variant="primary")
                with gr.Column():
                    audio_out = gr.Audio(label="Cloned speech (watermarked)", type="filepath")
                    report_out = gr.Markdown()
            plot_out = gr.Plot(label="Reference vs clone")
            examples = [[str(p), EXAMPLE_TEXT, False, True, "English"] for p in EXAMPLES if p.exists()]
            if examples:
                gr.Examples(examples, inputs=[ref_in, text_in, denoise_in, consent_in, lang_in], label="CMU ARCTIC examples")
            go.click(clone, inputs=[ref_in, text_in, denoise_in, consent_in, lang_in, consent_audio_in, challenge],
                     outputs=[audio_out, report_out, plot_out],
                     concurrency_limit=1)
        with gr.Tab("Check for watermark"):
            gr.Markdown("Upload any audio file to see whether it was made by this studio. The first 60 seconds are checked.")
            check_in = gr.Audio(sources=["upload"], type="filepath", label="Audio file")
            check_btn = gr.Button("Check")
            check_out = gr.Markdown()
            check_btn.click(check_file, inputs=check_in, outputs=check_out, concurrency_limit=2)
        gr.Markdown(
            f"Model: XTTS-v2 by Coqui, under the [Coqui Public Model License]({CPML_URL}) (non-commercial use only; "
            "this applies to the generated audio too). Watermark: AudioSeal (Meta, MIT). "
            "Example voices: CMU ARCTIC, Carnegie Mellon University. Clone only voices you have permission to use."
        )
    demo.queue(max_size=8)
    return demo


if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", server_port=7860, max_file_size=MAX_UPLOAD)
