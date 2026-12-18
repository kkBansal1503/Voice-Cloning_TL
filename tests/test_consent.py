import numpy as np

from conftest import SR, speech_like
from voiceclone import consent


def unit(v):
    v = np.asarray(v, dtype=np.float32)   # numpy, so the test runs in CI without PyTorch
    return v / np.linalg.norm(v)


def fakes(transcript, same_voice=True, watermark_p=0.0):
    a, b = unit([1.0, 0.0]), unit([1.0, 0.1] if same_voice else [0.0, 1.0])
    calls = iter([a, b])
    return dict(transcribe=lambda y: transcript, embed=lambda y: next(calls), detect=lambda y: watermark_p)


def setup():
    phrase, words = consent.new_phrase()
    return phrase, words, speech_like(4), speech_like(8)


def test_new_phrase_has_three_distinct_code_words():
    phrase, words = consent.new_phrase()
    assert len(set(words)) == 3 and all(w in phrase for w in words)


def test_correct_reading_by_same_voice_passes():
    phrase, words, rec, ref = setup()
    r = consent.verify(rec, ref, phrase, words, **fakes(phrase.upper()))
    assert r.ok, r.reason


def test_missing_code_word_fails():
    phrase, words, rec, ref = setup()
    r = consent.verify(rec, ref, phrase, words, **fakes(phrase.replace(words[1], "banana")))
    assert not r.ok and words[1] in r.reason


def test_other_voice_fails():
    phrase, words, rec, ref = setup()
    r = consent.verify(rec, ref, phrase, words, **fakes(phrase, same_voice=False))
    assert not r.ok and "does not match" in r.reason


def test_watermarked_recording_fails():
    phrase, words, rec, ref = setup()
    r = consent.verify(rec, ref, phrase, words, **fakes(phrase, watermark_p=0.99))
    assert not r.ok and "watermark" in r.reason


def test_silence_fails():
    phrase, words, _, ref = setup()
    r = consent.verify(np.zeros(4 * SR, np.float32), ref, phrase, words, **fakes(phrase))
    assert not r.ok and "silent" in r.reason


def test_challenges_are_single_use_and_expire():
    t = [0.0]
    store = consent.ChallengeStore(ttl_s=10, clock=lambda: t[0])
    cid, phrase = store.issue()
    assert store.take(cid)[0] == phrase
    assert store.take(cid) is None
    cid, _ = store.issue()
    t[0] = 11
    assert store.take(cid) is None
