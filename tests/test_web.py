"""The web app's routes (voiceclone/web.py). The cloning models are replaced by fakes."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceclone import api, service, web


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "WORK_DIR", tmp_path)
    out = tmp_path / "clone.wav"
    calls = []
    out.write_bytes(b"RIFFfake")
    tone = np.sin(np.linspace(0, 2000, 16000)).astype(np.float32)

    def clone_voice(ref, text, lang, progress=None, expressiveness=0.5):
        calls.append(expressiveness)
        progress(0.5, "Speaking sentence 1 of 1 (about 3 s in total on cpu)")
        if "explode" in text:
            raise service.RequestError("This text would take too long. Please shorten it.")
        return SimpleNamespace(path=out, band="high", similarity=0.812, seconds=1.2, device="cpu", reference=tone, clone=tone)

    monkeypatch.setattr(service, "load_reference", lambda p: "REF")
    monkeypatch.setattr(service, "clone_voice", clone_voice)
    def models():
        return None, "cpu"
    models.cache_info = lambda: SimpleNamespace(currsize=0)

    monkeypatch.setattr(service, "models", models)
    monkeypatch.setattr(service, "check_consent", lambda path, ref, phrase, words: SimpleNamespace(similarity=0.7))
    c = TestClient(api.create_api(api_keys=""))
    c.clone_calls = calls
    return c


def wait_for(client, job_id):
    for _ in range(200):
        job = client.get(f"/web/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_page_and_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Resonance" in page.text
    for path in ["/static/css/app.css", "/static/js/main.js", "/static/js/scene.js", "/static/vendor/three/three.module.js"]:
        assert client.get(path).status_code == 200, path


def test_every_local_file_the_page_names_exists():
    import re
    html = (web.WEB_DIR / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:href|src)="/static/([^"]+)"', html):
        assert (web.WEB_DIR / ref).exists(), ref


def test_config_lists_limits_and_examples(client):
    c = client.get("/web/api/config").json()
    assert c["max_text_chars"] == service.MAX_TEXT_CHARS and c["model"] == "Chatterbox"
    assert {s["id"] for s in c["samples"]} <= set(web.SAMPLES)
    assert 0 < c["scale"]["different"] < c["scale"]["same"] < 1


def test_samples_only_serves_known_clips(client):
    assert client.get("/web/samples/clb_reference.mp3").status_code == 200
    assert client.get("/web/samples/clb_reference.wav").status_code == 404
    assert client.get("/web/samples/..%2F..%2FREADME.md").status_code == 404


def test_clone_job_with_an_example_voice(client):
    r = client.post("/web/api/clone", data={"text": "Hello there.", "consent": "true", "sample": "clb"})
    assert r.status_code == 200
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "done" and job["progress"] == 1.0
    res = job["result"]
    assert res["similarity"] == 0.812 and res["band"] == "high" and res["consent_similarity"] is None
    assert res["reference"]["bands"] == 80 and res["reference"]["frames"] == len(res["reference"]["f0"])
    audio = client.get(res["audio_url"])
    assert audio.status_code == 200 and audio.content == b"RIFFfake"


def test_clone_with_an_upload_deletes_it_afterwards(client, tmp_path):
    r = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true"}, files={"reference": ("me.wav", b"voice")})
    assert wait_for(client, r.json()["job_id"])["status"] == "done"
    assert not list(tmp_path.glob("*_reference*"))


@pytest.mark.parametrize(("data", "message"), [
    ({"text": "Hello.", "sample": "clb"}, "permission"),
    ({"text": "Hello.", "consent": "true"}, "Upload or record"),
    ({"text": "   ", "consent": "true", "sample": "clb"}, "Type the text"),
    ({"text": "Hello.", "consent": "true", "sample": "nobody"}, "Unknown example"),
])
def test_clone_refuses_bad_requests(client, data, message):
    r = client.post("/web/api/clone", data=data)
    assert r.status_code == 400 and message in r.json()["error"]


def test_spoken_consent_can_be_required(client, monkeypatch):
    monkeypatch.setenv("VOICECLONE_REQUIRE_SPOKEN_CONSENT", "1")
    r = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true"}, files={"reference": ("me.wav", b"voice")})
    assert r.status_code == 400 and "spoken consent" in r.json()["error"]
    ok = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb"})   # example voices need no spoken check
    assert ok.status_code == 200
    wait_for(client, ok.json()["job_id"])
    cid = client.post("/web/api/consent").json()["challenge_id"]
    r = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb", "challenge_id": cid},
                    files={"consent_recording": ("c.wav", b"spoken")})
    assert wait_for(client, r.json()["job_id"])["result"]["consent_similarity"] == 0.7
    again = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb", "challenge_id": cid},
                        files={"consent_recording": ("c.wav", b"spoken")})
    assert again.status_code == 400 and "expired" in again.json()["error"]       # a phrase works once


def test_a_failed_job_reports_the_reason(client):
    r = client.post("/web/api/clone", data={"text": "explode", "consent": "true", "sample": "clb"})
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "error" and "shorten" in job["message"]


def test_unknown_job_is_404(client):
    assert client.get("/web/api/jobs/nope").status_code == 404
    assert client.get("/web/api/jobs/nope/audio").status_code == 404


def test_analysis_payload_shapes():
    import base64
    y = (0.3 * np.sin(2 * np.pi * 150 * np.arange(16000 * 8) / 16000)).astype(np.float32)   # 8 s at 150 Hz
    a = web.analysis_payload(y)
    assert a["frames"] <= web.MAX_FRAMES and len(base64.b64decode(a["mel"])) == a["bands"] * a["frames"]
    assert abs(a["f0_median"] - 150) < 5 and a["seconds"] == 8.0


def test_web_ui_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("VOICECLONE_WEB_UI", "0")
    c = TestClient(api.create_api(api_keys=""))
    assert c.get("/").status_code == 404 and c.get("/health").status_code == 200


def test_models_are_preloaded_at_startup(monkeypatch):
    pytest.importorskip("torch")                 # the watermark module needs it; the light CI set has none
    from voiceclone import watermark
    calls = []
    monkeypatch.setattr(service, "models", lambda: calls.append("models"))
    monkeypatch.setattr(watermark, "_models", lambda: calls.append("watermark"))
    with TestClient(api.create_api(api_keys="")):
        for _ in range(100):
            if len(calls) == 2:
                break
            time.sleep(0.02)
    assert calls == ["models", "watermark"]


def test_preload_can_be_switched_off(monkeypatch):
    calls = []
    monkeypatch.setenv("VOICECLONE_PRELOAD", "0")
    monkeypatch.setattr(service, "models", lambda: calls.append("models"))
    with TestClient(api.create_api(api_keys="")):
        time.sleep(0.1)
    assert calls == []


def test_cors_allows_only_the_listed_site(monkeypatch, client):
    monkeypatch.setenv("VOICECLONE_CORS_ORIGINS", "https://studio.example.app")
    c = TestClient(api.create_api(api_keys=""))
    ok = c.get("/web/api/config", headers={"Origin": "https://studio.example.app"})
    assert ok.headers.get("access-control-allow-origin") == "https://studio.example.app"
    other = c.get("/web/api/config", headers={"Origin": "https://elsewhere.example"})
    assert "access-control-allow-origin" not in other.headers


def test_forwarded_address_is_used_only_behind_a_trusted_proxy(monkeypatch):
    from starlette.requests import Request
    def req(xff):
        return Request({"type": "http", "headers": [(b"x-forwarded-for", xff.encode())], "client": ("10.0.0.1", 1)})
    assert api._client_key(req("1.1.1.1")) == api._client_key(req("2.2.2.2"))          # proxy address for everyone
    monkeypatch.setenv("VOICECLONE_TRUST_PROXY", "1")
    assert api._client_key(req("1.1.1.1")) != api._client_key(req("2.2.2.2"))


def test_expressiveness_reaches_the_model_and_is_checked(client):
    r = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb", "expressiveness": "0.8"})
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "done" and client.clone_calls[-1] == 0.8 and job["result"]["expressiveness"] == 0.8
    r = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb"})
    wait_for(client, r.json()["job_id"])
    assert client.clone_calls[-1] == 0.5                       # default when the page sends nothing
    bad = client.post("/web/api/clone", data={"text": "Hello.", "consent": "true", "sample": "clb", "expressiveness": "3"})
    assert bad.status_code == 400 and "Expressiveness" in bad.json()["error"]


def test_chatterbox_wrapper_passes_expressiveness():
    torch = pytest.importorskip("torch")                         # the light CI set has none
    from voiceclone.synthesis import ChatterboxVoice
    seen = {}

    class FakeModel:
        sr = 24000
        def prepare_conditionals(self, path, exaggeration=0.5):
            seen["prep"] = exaggeration
        def generate(self, text, exaggeration=0.5, cfg_weight=0.5):
            seen["gen"] = (exaggeration, cfg_weight)
            return torch.zeros(1, 10)

    v = ChatterboxVoice(FakeModel())
    v.set_voice("ref.wav", expressiveness=1.0)
    v.speak("Hi.")
    assert seen["prep"] == 1.0 and seen["gen"][0] == 1.0 and abs(seen["gen"][1] - 0.3) < 1e-9
    v.set_voice("ref.wav")
    v.speak("Hi.")
    assert seen["gen"] == (0.5, 0.5)                              # the default is the model's own default
