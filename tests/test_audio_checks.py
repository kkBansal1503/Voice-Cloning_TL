import numpy as np
import pytest

from voiceclone import audio_checks as ac
from conftest import SR, speech_like


def test_silence_is_rejected(wav):
    y = ac.load_audio(wav(np.zeros(10 * SR, np.float32)))
    with pytest.raises(ac.AudioInputError, match="silent"):
        ac.prepare_reference(y)


def test_too_little_speech_is_rejected(wav):
    y = np.concatenate([speech_like(1.5), np.zeros(5 * SR, np.float32)])
    with pytest.raises(ac.AudioInputError, match="speech was found"):
        ac.prepare_reference(ac.load_audio(wav(y)))


def test_corrupt_file_gives_user_message(tmp_path):
    bad = tmp_path / "fake.wav"
    bad.write_bytes(b"not audio at all" * 100)
    with pytest.raises(ac.AudioInputError, match="Could not read"):
        ac.load_audio(bad)


def test_long_upload_is_only_partly_decoded(wav):
    y = ac.load_audio(wav(speech_like(90)), max_seconds=60)
    assert len(y) == 60 * SR


def test_stereo_48k_becomes_mono_16k(wav):
    y = ac.load_audio(wav(speech_like(4, sr=48000), sr=48000, channels=2))
    assert y.ndim == 1 and abs(len(y) - 4 * SR) <= 1


def test_reference_is_normalised_and_cut(wav):
    ref = ac.prepare_reference(ac.load_audio(wav(speech_like(30) * 0.05)))
    assert len(ref) <= ac.MAX_REF_S * SR
    assert ac.rms_dbfs(ref) == pytest.approx(ac.TARGET_RMS_DBFS, abs=1.0)
    assert np.max(np.abs(ref)) <= 1.0


@pytest.mark.parametrize(("sim", "band"), [(0.70, "high"), (0.55, "high"), (0.40, "medium"), (0.20, "low"), (-0.1, "low")])
def test_match_band(sim, band):
    assert ac.match_band(sim) == band


def test_mp3_upload_is_read(tmp_path):
    import soundfile as sf
    path = tmp_path / "voice.mp3"
    sf.write(path, speech_like(5), SR, format="MP3", subtype="MPEG_LAYER_III")
    y = ac.load_audio(path)
    assert abs(len(y) - 5 * SR) < SR * 0.1
