"""Watermark round trip. Needs the AudioSeal models (downloaded on first use)."""
import numpy as np
import pytest

pytest.importorskip("audioseal")
from voiceclone import watermark
from conftest import ROOT

# A real CMU ARCTIC recording that ships with the repo (site samples). Synthetic tones are
# detected but their 16-bit ID does not always decode, so real speech is used here.
SPEECH = ROOT / "site" / "assets" / "audio" / "clb_real.mp3"


@pytest.mark.slow
def test_embed_then_detect_at_24k_and_after_resampling():
    import librosa
    y, _ = librosa.load(SPEECH, sr=24000)
    marked = watermark.embed(y, 24000)
    prob, id_ok = watermark.detect(marked, 24000)
    assert prob > 0.5 and id_ok
    prob16, _ = watermark.detect(librosa.resample(marked, orig_sr=24000, target_sr=16000), 16000)
    assert prob16 > 0.5
    assert watermark.detect(y, 24000)[0] < 0.5


def test_tags_round_trip(tmp_path):
    path = tmp_path / "t.wav"
    watermark.save_tagged(path, np.zeros(1600, np.float32), 16000)
    assert "AI-generated" in watermark.read_tags(path)["title"]
