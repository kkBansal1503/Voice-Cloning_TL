"""Speaker similarity (ECAPA) and intelligibility (Whisper word error rate).

Models load on first use and are cached, so importing this module is cheap.
"""
import os
import re
from functools import cache, lru_cache

import numpy as np

from voiceclone.config import ANALYSIS_SR


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def ecapa():
    """SpeechBrain ECAPA-TDNN speaker encoder trained on VoxCeleb."""
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                          savedir=os.environ.get("ECAPA_DIR", "pretrained_models/spkrec-ecapa-voxceleb"),
                                          run_opts={"device": device()})


@lru_cache(maxsize=1)
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("small.en", device="cpu", compute_type="int8")


def embed_audio(y):
    """Unit-length speaker embedding of a 16 kHz mono float array."""
    import torch
    with torch.no_grad():
        e = ecapa().encode_batch(torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0)).squeeze()
    return torch.nn.functional.normalize(e.cpu(), dim=0)


@cache
def embed_file(path):
    import librosa
    y, _ = librosa.load(str(path), sr=ANALYSIS_SR, mono=True)
    return embed_audio(y)


def similarity(a, b):
    """Cosine similarity between two speaker embeddings."""
    return float((a * b).sum())


def file_similarity(a, b):
    return similarity(embed_file(str(a)), embed_file(str(b)))


def normalise(text):
    """Lower-case, spell out 'etc.', drop punctuation: one rule for references and transcripts."""
    text = text.lower().replace("etc.", "et cetera").replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return " ".join(text.split())


def heldout_ids(all_ids, current_id):
    """The sentences to compare a clip against: every test sentence except its own."""
    return [i for i in all_ids if i != current_id]


def transcribe(path):
    segments, _ = whisper().transcribe(str(path), beam_size=5, language="en")
    return " ".join(s.text for s in segments).strip()


def transcribe_audio(y):
    """Transcribe a 16 kHz mono float array."""
    segments, _ = whisper().transcribe(np.asarray(y, dtype=np.float32), beam_size=5, language="en")
    return " ".join(s.text for s in segments).strip()


def gap_closed(sim, same=None, different=None):
    """Where a similarity sits between 'different person' (0 %) and 'same person' (100 %)."""
    from voiceclone.config import DIFFERENT_SPEAKER_SIM, SAME_SPEAKER_SIM
    same = SAME_SPEAKER_SIM if same is None else same
    different = DIFFERENT_SPEAKER_SIM if different is None else different
    return (sim - different) / (same - different) * 100
