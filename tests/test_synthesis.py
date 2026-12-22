import numpy as np
import pytest

from voiceclone.synthesis import GenerationTimeout, split_sentences, synthesize


class FakeVoice:
    """Stands in for Chatterbox: returns one second of audio per sentence and advances a fake clock."""
    sample_rate = 100

    def __init__(self, clock, seconds_per_call=1.0):
        self.clock, self.seconds_per_call, self.calls = clock, seconds_per_call, []

    def speak(self, text):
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
    audio, sr = synthesize(FakeVoice(clock), "One. Two.", budget_s=100, clock=clock)
    assert sr == 100 and len(audio) == 100 + 15 + 100


def test_too_long_text_is_refused_before_any_work():
    clock = Clock()
    tts = FakeVoice(clock)
    with pytest.raises(GenerationTimeout, match="shorten"):
        synthesize(tts, "a" * 1000, device="cpu", budget_s=10, clock=clock)
    assert tts.calls == []


def test_generation_stops_when_budget_is_spent():
    clock = Clock()
    tts = FakeVoice(clock, seconds_per_call=5.0)
    with pytest.raises(GenerationTimeout, match="2 of 4 sentences"):
        synthesize(tts, "A. B. C. D.", device="cpu", budget_s=9, clock=clock)
    assert len(tts.calls) == 2


def test_chatterbox_wrapper_prepares_voice_then_speaks():
    torch = pytest.importorskip("torch")  # not installed in the light CI environment

    from voiceclone.synthesis import ChatterboxVoice

    class Model:
        sr = 24000
        prepared = None

        def prepare_conditionals(self, path, exaggeration=0.5):
            self.prepared = path

        def generate(self, text, exaggeration=0.5, cfg_weight=0.5):
            assert self.prepared, "voice must be prepared first"
            return torch.ones(1, 240)

    m = Model()
    v = ChatterboxVoice(m)
    v.set_voice("ref.wav")
    assert v.sample_rate == 24000 and m.prepared == "ref.wav" and v.speak("Hi.").shape == (240,)
