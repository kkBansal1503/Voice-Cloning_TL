"""Spoken consent check (audit section 5).

The person whose voice is cloned reads a random phrase aloud. The recording passes only if:
  1. it contains real speech (not silence);
  2. it does not carry this studio's watermark (so a clone made here can't be replayed);
  3. the transcript contains the phrase, including all three random code words;
  4. the voice matches the voice sample (ECAPA similarity >= SPEAKER_THRESHOLD).

How the threshold was chosen (data/reports/scores_v3/consent_threshold.csv): 120 real CMU ARCTIC
sentences scored against 10 s references. Same speaker: lowest 0.470. Different speaker: highest
0.393 (360 pairs). 0.43 lies between them; on this data it makes no errors either way.

Limits, stated plainly:
  - 4 speakers is a small sample; the error rates on real users are unknown.
  - A good clone can pass check 4 (Chatterbox clones score 0.755 on average against their own
    reference, XTTS-v2 clones 0.578; data/reports/scores_v3/), and check 2 only catches this studio's watermark. The check
    raises the effort needed to misuse the studio; it does not make misuse impossible.
"""
import re
import secrets
import time
from dataclasses import dataclass, field

import numpy as np

from voiceclone.config import ANALYSIS_SR

SPEAKER_THRESHOLD = 0.43
MAX_PHRASE_WER = 0.25
CHALLENGE_TTL_S = 600
MIN_CONSENT_SPEECH_S = 1.5

# Short, distinct, easy-to-say words that Whisper transcribes reliably.
CODE_WORDS = (
    "apple", "river", "garden", "silver", "orange", "window", "candle", "pencil", "rocket", "forest",
    "button", "yellow", "summer", "basket", "planet", "dragon", "copper", "island", "jacket", "ladder",
    "marble", "napkin", "pepper", "rabbit", "saddle", "tiger", "violin", "walnut", "anchor", "bridge",
    "castle", "dolphin", "engine", "falcon", "guitar", "harbor", "kettle", "lemon", "meadow", "nickel",
    "oyster", "parrot", "quartz", "ribbon", "spider", "tunnel", "velvet", "wizard", "zebra", "blanket",
    "cactus", "donkey", "feather", "goblet", "helmet", "igloo", "jungle", "koala", "lantern", "mitten",
    "noodle", "otter", "puzzle", "rooster",
)
TEMPLATE = "I agree to have my voice cloned. My code words are {}, {} and {}."


def new_phrase(rng=secrets.SystemRandom()):  # noqa: B008  (one shared OS-backed generator)
    words = rng.sample(CODE_WORDS, 3)
    return TEMPLATE.format(*words), words


def _words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def phrase_matches(transcript, phrase, code_words):
    """All code words must be heard, and the whole phrase must match closely."""
    import jiwer
    heard = set(_words(transcript))
    missing = [w for w in code_words if w not in heard]
    wer = jiwer.wer(" ".join(_words(phrase)), " ".join(_words(transcript)) or "-")
    return not missing and wer <= MAX_PHRASE_WER, wer, missing


@dataclass
class ConsentResult:
    ok: bool
    reason: str
    similarity: float | None = None
    transcript: str | None = None
    details: dict = field(default_factory=dict)


def verify(consent_y, reference_y, phrase, code_words, *, transcribe=None, embed=None, detect=None):
    """Check a consent recording against the phrase and the voice sample (both 16 kHz mono).
    The model calls can be replaced (transcribe, embed, detect) so the logic is testable."""
    from voiceclone import audio_checks as ac
    from voiceclone import metrics
    transcribe = transcribe or metrics.transcribe_audio
    embed = embed or metrics.embed_audio
    if detect is None:
        from voiceclone import watermark

        def detect(y):
            return watermark.detect(y, ANALYSIS_SR)[0]

    consent_y = np.asarray(consent_y, dtype=np.float32)
    if ac.rms_dbfs(consent_y) < ac.MIN_RMS_DBFS or len(consent_y) < MIN_CONSENT_SPEECH_S * ANALYSIS_SR:
        return ConsentResult(False, "The consent recording is silent or too short. Please read the whole phrase aloud.")
    p_mark = detect(consent_y)
    if p_mark > 0.5:
        return ConsentResult(False, "The consent recording carries this studio's AI watermark, so it is not a live recording.",
                             details={"watermark_p": p_mark})
    transcript = transcribe(consent_y)
    ok, wer, missing = phrase_matches(transcript, phrase, code_words)
    if not ok:
        what = f"the code words {', '.join(missing)} were not heard" if missing else f"too many words differ ({wer:.0%})"
        return ConsentResult(False, f"The consent phrase did not match: {what}. Please read the phrase exactly as shown.",
                             transcript=transcript, details={"phrase_wer": wer})
    sim = metrics.similarity(embed(consent_y), embed(reference_y))
    if sim < SPEAKER_THRESHOLD:
        return ConsentResult(False, "The voice reading the consent phrase does not match the voice sample. "
                             "The person in the sample must record the consent themselves.",
                             similarity=sim, transcript=transcript)
    return ConsentResult(True, "Consent verified: the phrase was read by the same voice as the sample.",
                         similarity=sim, transcript=transcript, details={"phrase_wer": wer})


class ChallengeStore:
    """Single-use consent phrases that expire. In memory: fine for one server process; a
    multi-worker deployment would keep these in Redis or a database instead."""

    def __init__(self, ttl_s=CHALLENGE_TTL_S, clock=time.monotonic):
        self.ttl_s, self.clock, self._items = ttl_s, clock, {}

    def issue(self):
        self._purge()
        cid = secrets.token_urlsafe(12)
        phrase, words = new_phrase()
        self._items[cid] = (phrase, words, self.clock() + self.ttl_s)
        return cid, phrase

    def take(self, cid):
        """Return (phrase, code_words) and forget the challenge, or None if unknown or expired."""
        self._purge()
        item = self._items.pop(cid, None)
        return None if item is None else item[:2]

    def _purge(self):
        now = self.clock()
        for k in [k for k, v in self._items.items() if v[2] < now]:
            del self._items[k]
