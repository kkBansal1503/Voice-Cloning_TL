"""HTTP API tests. The pipeline functions are replaced, so no model is loaded."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from voiceclone import api, service


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "WORK_DIR", tmp_path)
    out = tmp_path / "out_clone.wav"
    out.write_bytes(b"RIFF....WAVE")
    seen = {}

    def check_consent(path, ref, phrase, words):
        seen["phrase"] = phrase
        if "bad" in path.read_bytes().decode():
            raise service.RequestError("The consent phrase did not match.")
        return SimpleNamespace(similarity=0.61)

    monkeypatch.setattr(service, "load_reference", lambda p, denoise=False: "REF")
    monkeypatch.setattr(service, "check_consent", check_consent)
    monkeypatch.setattr(service, "clone_voice", lambda ref, text, lang: SimpleNamespace(
        path=out, band="high", similarity=0.55, seconds=1.0))
    return seen


def files(consent=b"good"):
    return {"reference": ("ref.wav", b"voice"), "consent_recording": ("c.wav", consent)}


def clone(client, cid, text="Hello there.", consent=b"good"):
    return client.post("/v1/clone", files=files(consent), data={"challenge_id": cid, "text": text})


def test_health():
    r = TestClient(api.create_api(api_keys="")).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.headers["X-Request-ID"]


def test_clone_with_spoken_consent(fake_pipeline, tmp_path):
    client = TestClient(api.create_api(api_keys=""))
    c = client.post("/v1/consent").json()
    r = clone(client, c["challenge_id"])
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav" and r.headers["X-Voice-Match"] == "high"
    assert fake_pipeline["phrase"] == c["phrase"]
    assert not [p for p in tmp_path.iterdir() if "reference" in p.name or "consent" in p.name]  # uploads deleted


def test_challenge_is_single_use(fake_pipeline):
    client = TestClient(api.create_api(api_keys=""))
    cid = client.post("/v1/consent").json()["challenge_id"]
    assert clone(client, cid).status_code == 200
    r = clone(client, cid)
    assert r.status_code == 400 and "challenge" in r.json()["error"]


def test_failed_consent_is_refused(fake_pipeline):
    client = TestClient(api.create_api(api_keys=""))
    cid = client.post("/v1/consent").json()["challenge_id"]
    r = clone(client, cid, consent=b"bad")
    assert r.status_code == 400 and "did not match" in r.json()["error"]


def test_bad_text_is_refused(fake_pipeline):
    client = TestClient(api.create_api(api_keys=""))
    cid = client.post("/v1/consent").json()["challenge_id"]
    assert clone(client, cid, text="a" * 401).status_code == 400


def test_api_key_required_when_configured():
    client = TestClient(api.create_api(api_keys="k1,k2"))
    assert client.post("/v1/consent").status_code == 401
    assert client.post("/v1/consent", headers={"X-API-Key": "k2"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_clone_rate_limit(fake_pipeline):
    client = TestClient(api.create_api(api_keys="", clone_limit=2))
    codes = [clone(client, client.post("/v1/consent").json()["challenge_id"]).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_upload_size_limit(fake_pipeline, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    client = TestClient(api.create_api(api_keys=""))
    cid = client.post("/v1/consent").json()["challenge_id"]
    r = client.post("/v1/clone", files={"reference": ("r.wav", b"x" * 100), "consent_recording": ("c.wav", b"good")},
                    data={"challenge_id": cid, "text": "Hi."})
    assert r.status_code == 413


def test_rate_limiter_window():
    t = [0.0]
    rl = api.RateLimiter(2, 10, clock=lambda: t[0])
    assert rl.allow("a")[0] and rl.allow("a")[0] and not rl.allow("a")[0]
    assert rl.allow("b")[0]
    t[0] = 10.5
    assert rl.allow("a")[0]
