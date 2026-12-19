"""HTTP API for the voice cloning pipeline (audit section 5).

    uvicorn voiceclone.api:app --host 0.0.0.0 --port 8000      # docs at /docs

Endpoints:
    GET  /                 the web app (voiceclone/web.py; turn off with VOICECLONE_WEB_UI=0)
    GET  /health           liveness, and whether the models are loaded
    POST /v1/consent       issue a single-use consent phrase (expires after 10 minutes)
    POST /v1/clone         reference + spoken consent + text -> watermarked WAV
    POST /v1/detect        does an audio file carry this studio's watermark?

The /v1 API always requires spoken consent. The web app asks for a ticked consent box and makes
spoken consent optional (compulsory with VOICECLONE_REQUIRE_SPOKEN_CONSENT=1). API keys apply to
/v1 only; the web app's routes share the same rate limits.

Settings (environment variables):
    VOICECLONE_API_KEYS    comma-separated keys; if set, every /v1 call needs header X-API-Key
    VOICECLONE_CLONE_LIMIT clone requests per client per hour (default 20)
    VOICECLONE_MAX_WAITING clone requests allowed to wait for the model (default 4)
    VOICECLONE_CORS_ORIGINS comma-separated sites allowed to call the web routes from a browser
                           (for a page hosted elsewhere, e.g. https://example.vercel.app)
    VOICECLONE_TRUST_PROXY  1 behind a proxy (e.g. Hugging Face Spaces): rate limits use the first
                           X-Forwarded-For address instead of the proxy's

Limits of this design: rate limits, consent phrases and the queue live in this process's
memory, so run one worker process. Several workers would need Redis (or similar) for these.
"""
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from voiceclone import service
from voiceclone.consent import ChallengeStore
from voiceclone.service import RequestError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
log = logging.getLogger("voiceclone.api")


class RateLimiter:
    """At most `limit` events per `window_s` seconds for each key (sliding window)."""

    def __init__(self, limit, window_s, clock=time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._events = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key):
        now = self.clock()
        with self._lock:
            q = self._events[key]
            while q and q[0] <= now - self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return False, int(q[0] + self.window_s - now) + 1
            q.append(now)
            return True, 0


class ApiError(Exception):
    def __init__(self, status, message, headers=None):
        super().__init__(message)
        self.status, self.message, self.headers = status, message, headers or {}


def _client_key(request):
    key = request.headers.get("x-api-key")
    host = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded and os.environ.get("VOICECLONE_TRUST_PROXY") == "1":
        host = forwarded.split(",")[0].strip()
    raw = f"key:{key}" if key else f"ip:{host}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]      # logs never hold raw keys or IPs


async def _save_upload(upload, job, name):
    """Stream an upload to disk, refusing anything over MAX_UPLOAD_BYTES."""
    if upload is None:
        return None
    service.WORK_DIR.mkdir(parents=True, exist_ok=True)
    suffix = os.path.splitext(upload.filename or "")[1][:6] or ".bin"
    path = service.WORK_DIR / f"{job}_{name}{suffix}"
    size = 0
    with open(path, "wb") as f:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                f.close()
                path.unlink(missing_ok=True)
                raise ApiError(413, f"{name} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
            f.write(chunk)
    return path


def create_api(api_keys=None, clone_limit=None, max_waiting=None):
    api_keys = set(filter(None, (api_keys if api_keys is not None else os.environ.get("VOICECLONE_API_KEYS", "")).split(",")))
    clone_limit = clone_limit or int(os.environ.get("VOICECLONE_CLONE_LIMIT", "20"))
    max_waiting = max_waiting or int(os.environ.get("VOICECLONE_MAX_WAITING", "4"))

    app = FastAPI(title="Voice Cloning Studio API", version="0.6.0",
                  description="Zero-shot voice cloning (Chatterbox, MIT licence; English) with spoken consent and an AI watermark.")
    app.state.challenges = ChallengeStore()
    app.state.clone_limiter = RateLimiter(clone_limit, 3600)
    app.state.light_limiter = RateLimiter(120, 60)
    app.state.model_lock = threading.Lock()
    app.state.waiting = threading.BoundedSemaphore(max_waiting + 1)
    origins = [o.strip() for o in os.environ.get("VOICECLONE_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"],
                           expose_headers=["Content-Length", "Content-Range", "Accept-Ranges"])

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        start = time.perf_counter()
        status = 500
        try:
            if request.url.path.startswith("/v1/"):
                if api_keys and request.headers.get("x-api-key") not in api_keys:
                    raise ApiError(401, "Missing or invalid API key (header X-API-Key).")
                limiter = app.state.clone_limiter if request.url.path == "/v1/clone" else app.state.light_limiter
                ok, retry = limiter.allow(_client_key(request))
                if not ok:
                    raise ApiError(429, "Too many requests. Please wait and try again.", {"Retry-After": str(retry)})
            elif request.url.path.startswith("/web/api/") and request.method == "POST":
                limiter = app.state.clone_limiter if request.url.path == "/web/api/clone" else app.state.light_limiter
                ok, retry = limiter.allow(_client_key(request))
                if not ok:
                    raise ApiError(429, "Too many requests. Please wait and try again.", {"Retry-After": str(retry)})
            response = await call_next(request)
        except ApiError as e:
            response = JSONResponse({"error": e.message, "request_id": rid}, status_code=e.status, headers=e.headers)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        log.info(json.dumps({"request_id": rid, "method": request.method, "path": request.url.path, "status": status,
                             "ms": round((time.perf_counter() - start) * 1000), "client": _client_key(request)}))
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        return JSONResponse({"error": e.message}, status_code=e.status, headers=e.headers)

    @app.exception_handler(RequestError)
    async def request_error(request: Request, e: RequestError):
        return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/health")
    def health():
        return {"status": "ok", "models_loaded": service.models.cache_info().currsize > 0}

    @app.post("/v1/consent")
    def consent_phrase():
        cid, phrase = app.state.challenges.issue()
        return {"challenge_id": cid, "phrase": phrase, "expires_in_s": app.state.challenges.ttl_s,
                "instructions": "The person whose voice is in the reference reads this phrase aloud; "
                                "send the recording to /v1/clone as consent_recording."}

    @app.post("/v1/clone", response_class=FileResponse,
              responses={200: {"content": {"audio/wav": {}}, "description": "Watermarked clone"}})
    async def clone(reference: UploadFile = File(...), consent_recording: UploadFile = File(...),  # noqa: B008
                    challenge_id: str = Form(...), text: str = Form(...), language: str = Form("English")):
        text = service.check_text(text, language)
        challenge = app.state.challenges.take(challenge_id)
        if challenge is None:
            raise ApiError(400, "Unknown or expired challenge_id. Request a new phrase from /v1/consent.")
        job = uuid.uuid4().hex[:12]
        ref_path = consent_path = None
        try:
            ref_path = await _save_upload(reference, job, "reference")
            consent_path = await _save_upload(consent_recording, job, "consent")
            if not app.state.waiting.acquire(blocking=False):
                raise ApiError(503, "The server is busy. Please try again in a minute.", {"Retry-After": "60"})
            try:
                from starlette.concurrency import run_in_threadpool

                def work():
                    with app.state.model_lock:            # one clone at a time per process
                        ref = service.load_reference(ref_path)
                        spoken = service.check_consent(consent_path, ref, *challenge)
                        return service.clone_voice(ref, text, language), spoken
                result, spoken = await run_in_threadpool(work)
            finally:
                app.state.waiting.release()
        finally:
            for p in (ref_path, consent_path):
                if p:
                    p.unlink(missing_ok=True)             # uploads never outlive the request
        return FileResponse(result.path, media_type="audio/wav", filename="clone.wav", headers={
            "X-Voice-Match": result.band, "X-Similarity": f"{result.similarity:.3f}",
            "X-Consent-Similarity": f"{spoken.similarity:.3f}", "X-Generation-Seconds": f"{result.seconds:.1f}",
            "X-License": service.MODEL_LICENSE_URL})

    @app.post("/v1/detect")
    async def detect(file: UploadFile = File(...)):  # noqa: B008
        job = uuid.uuid4().hex[:12]
        path = await _save_upload(file, job, "detect")
        try:
            return service.detect_file(path)
        finally:
            path.unlink(missing_ok=True)

    if os.environ.get("VOICECLONE_WEB_UI", "1") != "0":
        from voiceclone import web
        web.register(app, ApiError, _save_upload)
    return app


logging.basicConfig(level=logging.INFO, format="%(message)s")
app = create_api()
