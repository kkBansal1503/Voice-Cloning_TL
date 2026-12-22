"""The web app: the static front end in voiceclone/webapp plus the JSON routes it calls.

    GET  /                          the single-page app
    GET  /static/...                its CSS, JavaScript, fonts and the vendored Three.js
    GET  /web/api/config            limits, example voices and the similarity scale
    GET  /web/samples/<name>.mp3    CMU ARCTIC example clips (from site/assets/audio)
    POST /web/api/consent           a consent phrase to read aloud
    POST /web/api/clone             start a clone; returns a job id straight away
    GET  /web/api/jobs/<id>         progress, then the result with Mel-spectrogram and pitch data
    GET  /web/api/jobs/<id>/audio   the watermarked clone (WAV)
    POST /web/api/detect            does a file carry this studio's watermark?

Cloning runs in a background thread so the page can show real progress. Like the Gradio studio,
the web app asks for a ticked consent box; spoken consent is optional unless
VOICECLONE_REQUIRE_SPOKEN_CONSENT=1. Jobs live in this process's memory (one worker process).
"""
import base64
import logging
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voiceclone import service
from voiceclone.config import REF_SCALE_DIFFERENT, REF_SCALE_SAME
from voiceclone.service import RequestError
from voiceclone.synthesis import estimate_seconds

WEB_DIR = Path(__file__).parent / "webapp"
SAMPLE_DIR = service.ROOT / "site" / "assets" / "audio"
SAMPLES = {  # CMU ARCTIC speakers with a reference clip in SAMPLE_DIR
    "clb": "US English · female", "slt": "US English · female",
    "bdl": "US English · male", "rms": "US English · male",
}
SAMPLE_FILE = re.compile(r"^(clb|slt|bdl|rms)_(reference|real|chatterbox)\.mp3$")
MAX_FRAMES = 360          # spectrogram frames sent to the page (longer clips are thinned)
JOB_TTL_S = 3600
log = logging.getLogger("voiceclone.web")


def require_spoken_consent():
    return os.environ.get("VOICECLONE_REQUIRE_SPOKEN_CONSENT") == "1"


def analysis_payload(y):
    """Mel-spectrogram (80 bands, dB mapped to bytes) and pitch track of a 16 kHz signal,
    thinned to at most MAX_FRAMES frames, in a JSON-friendly form."""
    from voiceclone.analysis import FMAX, FMIN, HOP, N_MELS, SR, mel_db, pitch
    mel = mel_db(y)                                           # (bands, frames), dB in [-80, 0]
    _, f0 = pitch(y)
    step = max(1, math.ceil(mel.shape[1] / MAX_FRAMES))
    mel, f0 = mel[:, ::step], f0[::step]
    levels = np.clip((mel + 80.0) / 80.0 * 255.0, 0, 255).astype(np.uint8)
    voiced = f0[~np.isnan(f0)]
    return {
        "mel": base64.b64encode(levels.tobytes()).decode("ascii"),   # row-major: band, then frame
        "bands": N_MELS, "frames": int(levels.shape[1]), "frame_s": HOP * step / SR,
        "seconds": round(len(y) / SR, 2),
        "f0": [None if np.isnan(v) else round(float(v), 1) for v in f0],
        "f0_median": round(float(np.median(voiced)), 1) if voiced.size else None,
        "f0_min": FMIN, "f0_max": FMAX,
    }


class Jobs:
    """Clone jobs by id. In memory; old jobs are forgotten after JOB_TTL_S."""

    def __init__(self, ttl_s=JOB_TTL_S, clock=time.time):
        self.ttl_s, self.clock, self._jobs, self._lock = ttl_s, clock, {}, threading.Lock()

    def create(self):
        jid = uuid.uuid4().hex[:16]
        with self._lock:
            now = self.clock()
            for k in [k for k, j in self._jobs.items() if now - j["created"] > self.ttl_s]:
                del self._jobs[k]
            self._jobs[jid] = {"status": "queued", "progress": 0.0, "message": "Waiting for the model", "created": now}
        return jid

    def update(self, jid, **fields):
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(fields)

    def get(self, jid):
        with self._lock:
            job = self._jobs.get(jid)
            return dict(job) if job else None


def register(app, api_error, save_upload):
    """Add the web app's routes to the FastAPI app made in voiceclone/api.py."""
    jobs = app.state.jobs = Jobs()

    def preload():
        """Load the cloning, speaker and watermark models before the first request, so it does not wait for them."""
        try:
            with app.state.model_lock:
                service.models()
                from voiceclone import watermark
                watermark._models()
        except Exception as e:                       # the first clone will try again and report the error
            print("Model preload failed:", e, flush=True)

    if os.environ.get("VOICECLONE_PRELOAD", "1") != "0":
        app.router.on_startup.append(lambda: threading.Thread(target=preload, name="preload", daemon=True).start())

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/web/api/config", include_in_schema=False)
    def config():
        samples = [{"id": s, "label": label, "url": f"/web/samples/{s}_reference.mp3"}
                   for s, label in SAMPLES.items() if (SAMPLE_DIR / f"{s}_reference.mp3").exists()]
        pairs = [{"id": s, "label": SAMPLES[s], "real": f"/web/samples/{s}_real.mp3", "clone": f"/web/samples/{s}_chatterbox.mp3"}
                 for s in SAMPLES if (SAMPLE_DIR / f"{s}_chatterbox.mp3").exists() and (SAMPLE_DIR / f"{s}_real.mp3").exists()]
        return {"max_text_chars": service.MAX_TEXT_CHARS, "require_spoken_consent": require_spoken_consent(),
                "samples": samples, "pairs": pairs, "model": service.MODEL_NAME, "license_url": service.MODEL_LICENSE_URL,
                "scale": {"same": REF_SCALE_SAME, "different": REF_SCALE_DIFFERENT},
                "models_loaded": service.models.cache_info().currsize > 0}

    @app.get("/web/samples/{name}", include_in_schema=False)
    def sample(name: str):
        if not SAMPLE_FILE.match(name) or not (SAMPLE_DIR / name).exists():
            raise api_error(404, "No such example clip.")
        return FileResponse(SAMPLE_DIR / name, media_type="audio/mpeg")

    @app.post("/web/api/consent", include_in_schema=False)
    def consent_phrase():
        cid, phrase = app.state.challenges.issue()
        return {"challenge_id": cid, "phrase": phrase, "expires_in_s": app.state.challenges.ttl_s}

    @app.post("/web/api/clone", include_in_schema=False)
    async def clone(text: str = Form(...), consent: bool = Form(False), sample: str = Form(""),
                    reference: UploadFile | None = File(None), consent_recording: UploadFile | None = File(None),  # noqa: B008
                    challenge_id: str = Form(""), expressiveness: float = Form(0.5)):
        if not consent:
            raise RequestError("Please confirm you have the speaker's permission to clone this voice.")
        text = service.check_text(text, "English")
        lo, hi = service.EXPRESSIVENESS_RANGE
        if not lo <= expressiveness <= hi:
            raise RequestError(f"Expressiveness must be between {lo} and {hi}.")
        if sample and sample not in SAMPLES:
            raise RequestError("Unknown example voice.")
        if not sample and reference is None:
            raise RequestError("Upload or record a voice sample first.")
        # The example voices are published research recordings, so the spoken check applies to uploads and recordings.
        if require_spoken_consent() and consent_recording is None and not sample:
            raise RequestError("This studio requires spoken consent: get a phrase and record the speaker reading it.")
        challenge = None
        if consent_recording is not None:
            challenge = app.state.challenges.take(challenge_id)
            if challenge is None:
                raise api_error(400, "The consent phrase has expired. Get a new phrase and record it again.")
        jid = jobs.create()
        uploads = []
        try:
            if sample:
                ref_path = SAMPLE_DIR / f"{sample}_reference.mp3"
            else:
                ref_path = await save_upload(reference, jid, "reference")
                uploads.append(ref_path)
            consent_path = None
            if consent_recording is not None:
                consent_path = await save_upload(consent_recording, jid, "consent")
                uploads.append(consent_path)
            if not app.state.waiting.acquire(blocking=False):
                raise api_error(503, "The studio is busy with other clones. Please try again in a minute.", {"Retry-After": "60"})
        except Exception:
            for p in uploads:
                p.unlink(missing_ok=True)
            raise

        def work():
            try:
                with app.state.model_lock:                 # one clone at a time per process
                    jobs.update(jid, status="running", progress=0.04, message="Checking the voice sample")
                    ref = service.load_reference(ref_path)
                    spoken = None
                    if challenge:
                        jobs.update(jid, progress=0.08, message="Checking the spoken consent")
                        spoken = service.check_consent(consent_path, ref, *challenge)
                    jobs.update(jid, progress=0.12, message="Loading the voice model")
                    _, device = service.models()
                    jobs.update(jid, estimate_s=round(estimate_seconds(text, device), 1))
                    result = service.clone_voice(ref, text, "English", expressiveness=expressiveness,
                                                 progress=lambda f, d: jobs.update(jid, progress=float(f), message=d))
                    jobs.update(jid, progress=0.95, message="Drawing the comparison")
                    payload = {
                        "similarity": round(float(result.similarity), 3), "band": result.band,
                        "seconds": round(result.seconds, 1), "device": result.device, "text": text, "expressiveness": expressiveness,
                        "consent_similarity": round(float(spoken.similarity), 3) if spoken else None,
                        "audio_url": f"/web/api/jobs/{jid}/audio",
                        "reference": analysis_payload(result.reference), "clone": analysis_payload(result.clone),
                    }
                jobs.update(jid, status="done", progress=1.0, message="Done", result=payload, path=str(result.path))
            except RequestError as e:
                jobs.update(jid, status="error", message=str(e))
            except Exception:
                log.exception("clone job %s failed", jid)
                jobs.update(jid, status="error", message="Something went wrong on the server. Please try again.")
            finally:
                app.state.waiting.release()
                for p in uploads:
                    p.unlink(missing_ok=True)              # uploads never outlive the job

        threading.Thread(target=work, name=f"clone-{jid}", daemon=True).start()
        return {"job_id": jid}

    @app.get("/web/api/jobs/{jid}", include_in_schema=False)
    def job_status(jid: str):
        job = jobs.get(jid)
        if job is None:
            raise api_error(404, "This clone is no longer available. Please make it again.")
        out = {k: job[k] for k in ("status", "progress", "message")}
        out["estimate_s"] = job.get("estimate_s")
        if job["status"] == "done":
            out["result"] = job["result"]
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @app.get("/web/api/jobs/{jid}/audio", include_in_schema=False)
    def job_audio(jid: str):
        job = jobs.get(jid)
        if job is None or job["status"] != "done" or not Path(job["path"]).exists():
            raise api_error(404, "This clone has been deleted (clones are kept for an hour). Please make it again.")
        return FileResponse(job["path"], media_type="audio/wav", filename="voice-clone.wav")

    @app.post("/web/api/detect", include_in_schema=False)
    async def detect(file: UploadFile = File(...)):  # noqa: B008
        path = await save_upload(file, uuid.uuid4().hex[:12], "detect")
        try:
            return service.detect_file(path)
        finally:
            path.unlink(missing_ok=True)
