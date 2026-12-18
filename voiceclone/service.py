"""The cloning pipeline, shared by the Gradio studio (app.py) and the HTTP API (api.py).

Errors meant for the user are raised as RequestError with a plain message; each front end
turns them into its own error format. Models load on first use.
"""
import os
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from voiceclone import audio_checks as ac
from voiceclone import metrics
from voiceclone.config import XTTS_LANGUAGES

ROOT = Path(__file__).resolve().parents[1]
CPML_URL = "https://coqui.ai/cpml"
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


@lru_cache(maxsize=1)
def models():
    """Load XTTS-v2 (and warm up the ECAPA speaker encoder) once, on first use."""
    from TTS.api import TTS
    device = metrics.device()
    print("Loading XTTS-v2 and ECAPA on", device, flush=True)
    xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    metrics.ecapa()
    return xtts, device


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
    if language not in XTTS_LANGUAGES:
        raise RequestError("Choose one of the listed languages.")
    return text


def load_reference(path, denoise=False):
    if not path:
        raise RequestError("Upload or record a voice sample first.")
    try:
        return ac.prepare_reference(ac.load_audio(path), denoise=denoise)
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


def clone_voice(reference, text, language, progress=None):
    """Speak `text` in the voice of `reference` (16 kHz array from load_reference).
    Returns a CloneResult; the output is watermarked and tagged."""
    import soundfile as sf

    from voiceclone import watermark
    from voiceclone.synthesis import GenerationTimeout, estimate_seconds, synthesize

    progress = progress or (lambda f, d: None)
    clean_old_outputs()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    job = uuid.uuid4().hex[:12]
    ref_file, out_file = WORK_DIR / f"{job}_ref.wav", WORK_DIR / f"{job}_clone.wav"
    xtts, device = models()
    try:
        sf.write(ref_file, reference, ac.SR)
        start = time.time()
        est = estimate_seconds(text, device)
        audio, out_sr = synthesize(
            xtts, text, [str(ref_file)], XTTS_LANGUAGES[language], device=device,
            progress=lambda f, d: progress(0.15 + 0.6 * f, f"{d} (about {est:.0f} s in total on {device})"))
        seconds = time.time() - start
        progress(0.8, "Adding the AI watermark")
        watermark.save_tagged(out_file, watermark.embed(audio, out_sr), out_sr)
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
