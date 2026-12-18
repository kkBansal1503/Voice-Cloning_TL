import numpy as np
import pytest

from voiceclone import analysis as analyze
from conftest import speech_like


def test_pitch_of_150hz_tone():
    _, f0 = analyze.pitch(speech_like(2, f0=150.0))
    assert np.nanmedian(f0) == pytest.approx(150.0, rel=0.03)


def test_mel_shape():
    m = analyze.mel_db(speech_like(1))
    assert m.shape[0] == analyze.N_MELS
