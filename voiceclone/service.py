"""The cloning pipeline, shared by the Gradio studio (app.py) and the HTTP API (api.py).

Errors meant for the user are raised as RequestError with a plain message; each front end
turns them into its own error format. Models load on first use.
"""
import os
import threading
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from voiceclone import audio_checks as ac
from voiceclone import metrics
from voiceclone.config import LANGUAGES

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "Chatterbox"
# MIT for the code (github.com/resemble-ai/chatterbox LICENSE) and the weights (ResembleAI/chatterbox model card).
MODEL_LICENSE_URL = "https://github.com/resemble-ai/chatterbox/blob/master/LICENSE"
MAX_TEXT_CHARS = 400
OUTPUT_TTL_S = 3600                      # clones are deleted after an hour
WORK_DIR = Path(os.environ.get("STUDIO_WORK_DIR", ROOT / ".studio_outputs"))


class RequestError(ValueError):
    """A problem with the request that the user can fix."""


@dataclass
class CloneResult:
    path: Path
    reference: object                    # 16 kHz float array actually used
    clone: object                        # 16 kHz float array of the output
    similarity: float
    band: str
    seconds: float
    device: str
    consent: object = None               # consent.ConsentResult when a spoken consent was checked


# The model holds one prepared voice at a time, so requests take turns (the API runs one worker).
_VOICE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def models():
    """Load Chatterbox (and warm up the ECAPA speaker encoder) once, on first use."""
    from chatterbox.tts import ChatterboxTTS

    from voiceclone.synthesis import ChatterboxVoice
    device = metrics.device()
    if device == "cpu":
        # PyTorch uses every core by default. On processors that mix fast and slow cores (for example
        # Intel Core Ultra) the fast ones then wait for the slow ones: on the development laptop 16 threads
        # took 74.7 s for one sentence and 6 threads 19.7 s. VOICECLONE_TORCH_THREADS overrides the number.
        import torch
        torch.set_num_threads(int(os.environ.get("VOICECLONE_TORCH_THREADS", "6")))
    print("Loading Chatterbox and ECAPA on", device, flush=True)
    voice = ChatterboxVoice(ChatterboxTTS.from_pretrained(device=device))
    metrics.ecapa()
    return voice, device


def clean_old_outputs(now=None):
    """Delete outputs older than OUTPUT_TTL_S, so disk use stays bounded."""
    now = now or time.time()
    if not WORK_DIR.exists():
        return 0
    removed = 0
    for f in WORK_DIR.glob("*.wav"):
        if now - f.stat().st_mtime > OUTPUT_TTL_S:
            f.unlink(missing_ok=True)
            removed += 1
    return removed


def check_text(text, language):
    text = (text or "").strip()
    if not text:
        raise RequestError("Type the text you want spoken.")
    if len(text) > MAX_TEXT_CHARS:
        raise RequestError(f"Please keep the text under {MAX_TEXT_CHARS} characters.")
    if language not in LANGUAGES:
        raise RequestError("Chatterbox speaks English only: choose English.")
    return text


def load_reference(path):
    """Noise reduction is not offered: it lowered Chatterbox's similarity for every noise type
    tested (white noise, babble, reverb; experiments/README.md section 4)."""
    if not path:
        raise RequestError("Upload or record a voice sample first.")
    try:
        return ac.prepare_reference(ac.load_audio(path), denoise=False)
    except ac.AudioInputError as e:
        raise RequestError(str(e)) from e


def check_consent(consent_path, reference, phrase, code_words):
    """Run the spoken consent check; raise RequestError if it fails."""
    from voiceclone import consent
    try:
        y = ac.load_audio(consent_path, max_seconds=30)
    except ac.AudioInputError as e:
        raise RequestError(f"Consent recording: {e}") from e
    result = consent.verify(y, reference, phrase, code_words)
    if not result.ok:
        raise RequestError(result.reason)
    return result


def similarity(a, b):
    """Cosine similarity of ECAPA speaker embeddings (both signals at 16 kHz)."""
    return metrics.similarity(metrics.embed_audio(a), metrics.embed_audio(b))


EXPRESSIVENESS_RANGE = (0.25, 1.0)     # calm .. dramatic; 0.5 is the model default


def clone_voice(reference, text, language, progress=None, expressiveness=0.5):
    """Speak `text` in the voice of `reference` (16 kHz array from load_reference).
    `expressiveness` (0.25-1.0, default 0.5) sets how calm or dramatic the delivery is.
    Returns a CloneResult; the output is watermarked and tagged."""
    import soundfile as sf

    from voiceclone import watermark
    from voiceclone.synthesis import GenerationTimeout, estimate_seconds, synthesize

    progress = progress or (lambda f, d: None)
    clean_old_outputs()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    job = uuid.uuid4().hex[:12]
    ref_file, out_file = WORK_DIR / f"{job}_ref.wav", WORK_DIR / f"{job}_clone.wav"
    voice, device = models()
    try:
        sf.write(ref_file, reference, ac.SR)
        start = time.time()
        est = estimate_seconds(text, device)
        with _VOICE_LOCK:
            voice.set_voice(ref_file, expressiveness=expressiveness)
            audio, out_sr = synthesize(
                voice, text, device=device,
                progress=lambda f, d: progress(0.15 + 0.6 * f, f"{d} (about {est:.0f} s in total on {device})"))
        seconds = time.time() - start
        progress(0.8, "Adding the AI watermark")
        watermark.save_tagged(out_file, watermark.embed(audio, out_sr), out_sr, model_name=MODEL_NAME)
    except GenerationTimeout as e:
        raise RequestError(str(e)) from e
    finally:
        ref_file.unlink(missing_ok=True)       # intermediate files never outlive the request

    progress(0.9, "Comparing voices")
    out = ac.load_audio(out_file)
    sim = similarity(reference, out)
    return CloneResult(out_file, reference, out, sim, ac.match_band(sim), seconds, device)


def detect_file(path):
    """Whether an audio file carries this studio's watermark (first 60 s are checked)."""
    from voiceclone import watermark
    if not path:
        raise RequestError("Upload an audio file to check.")
    try:
        y = ac.load_audio(path, max_seconds=ac.MAX_LOAD_S, sr=watermark.MODEL_SR)
    except ac.AudioInputError as e:
        raise RequestError(str(e)) from e
    prob, id_ok = watermark.detect(y, watermark.MODEL_SR)
    try:
        comment = watermark.read_tags(path).get("comment")
    except Exception:
        comment = None
    return {"watermarked": prob > 0.5, "confidence": round(float(prob), 3),
            "studio_id_matches": bool(id_ok and prob > 0.5), "metadata_comment": comment}
