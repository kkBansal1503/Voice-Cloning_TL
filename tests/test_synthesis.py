import numpy as np
import pytest

from voiceclone.synthesis import GenerationTimeout, split_sentences, synthesize


class FakeTTS:
    """Stands in for XTTS: returns one second of silence per call and advances a fake clock."""
    class synthesizer:
        output_sample_rate = 100

    def __init__(self, clock, seconds_per_call=1.0):
        self.clock, self.seconds_per_call, self.calls = clock, seconds_per_call, []

    def tts(self, text, speaker_wav, language, split_sentences):
        assert split_sentences is False
        self.calls.append(text)
        self.clock.t += self.seconds_per_call
        return np.ones(100, np.float32)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_split_sentences():
    assert split_sentences("Hello there.  How are you? Fine!") == ["Hello there.", "How are you?", "Fine!"]
    assert split_sentences("no punctuation") == ["no punctuation"]


def test_sentences_are_joined_with_pauses():
    clock = Clock()
    audio, sr = synthesize(FakeTTS(clock), "One. Two.", ["r.wav"], "en", budget_s=100, clock=clock)
    assert sr == 100 and len(audio) == 100 + 15 + 100


def test_too_long_text_is_refused_before_any_work():
    clock = Clock()
    tts = FakeTTS(clock)
    with pytest.raises(GenerationTimeout, match="shorten"):
        synthesize(tts, "a" * 1000, ["r.wav"], "en", device="cpu", budget_s=10, clock=clock)
    assert tts.calls == []


def test_generation_stops_when_budget_is_spent():
    clock = Clock()
    tts = FakeTTS(clock, seconds_per_call=5.0)
    with pytest.raises(GenerationTimeout, match="2 of 4 sentences"):
        synthesize(tts, "A. B. C. D.", ["r.wav"], "en", device="cpu", budget_s=9, clock=clock)
    assert len(tts.calls) == 2
