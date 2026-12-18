"""Studio guard rails. None of these load the cloning models."""
import os
import time

import gradio as gr
import numpy as np
import pytest

from voiceclone import app as studio
from voiceclone import service
from conftest import SR


def test_import_does_not_load_models():
    assert studio.models.cache_info().currsize == 0


@pytest.mark.parametrize(("args", "message"), [
    ((None, "hi", False, True), "Upload or record"),
    (("x.wav", "hi", False, False), "permission"),
    (("x.wav", "   ", False, True), "Type the text"),
    (("x.wav", "a" * 401, False, True), "under 400"),
])
def test_clone_rejects_bad_requests(args, message):
    with pytest.raises(gr.Error, match=message):
        studio.clone(*args, progress=lambda *a, **k: None)


def test_clone_rejects_unknown_language():
    with pytest.raises(gr.Error, match="language"):
        studio.clone("x.wav", "hi", False, True, language="Klingon", progress=lambda *a, **k: None)


def test_clone_rejects_silence_before_loading_models(wav):
    with pytest.raises(gr.Error, match="silent"):
        studio.clone(wav(np.zeros(8 * SR, np.float32)), "hello", False, True, progress=lambda *a, **k: None)
    assert studio.models.cache_info().currsize == 0


def test_old_outputs_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "WORK_DIR", tmp_path)
    old, new = tmp_path / "old_clone.wav", tmp_path / "new_clone.wav"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    past = time.time() - studio.OUTPUT_TTL_S - 10
    os.utime(old, (past, past))
    assert studio.clean_old_outputs() == 1
    assert not old.exists() and new.exists()


def test_app_builds_with_licence_link():
    demo = studio.create_app()
    assert studio.CPML_URL in str(demo.config)


def test_consent_recording_needs_a_phrase_first(wav):
    with pytest.raises(gr.Error, match="consent phrase first"):
        studio.clone("x.wav", "hello", False, True, "English", consent_audio="c.wav", challenge=None,
                     progress=lambda *a, **k: None)


def test_spoken_consent_can_be_required(monkeypatch):
    monkeypatch.setattr(studio, "REQUIRE_SPOKEN_CONSENT", True)
    with pytest.raises(gr.Error, match="requires spoken consent"):
        studio.clone("x.wav", "hello", False, True, progress=lambda *a, **k: None)
