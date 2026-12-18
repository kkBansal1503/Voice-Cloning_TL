"""Sentence-by-sentence synthesis with a time budget (audit H7).

A running XTTS call cannot be stopped safely from Python, so the timeout is cooperative:
  1. before starting, text that would clearly take longer than the budget is refused, using a
     measured speed for the device;
  2. the text is generated one sentence at a time, and generation stops between sentences
     once the budget is used up.
"""
import re
import time

import numpy as np

# Measured on this project's hardware: 400 characters took 62.9 s on a 16-thread CPU
# (≈0.16 s per character); a T4 GPU produced speech about 2x faster than real time.
SECONDS_PER_CHAR = {"cpu": 0.16, "cuda": 0.03}
DEFAULT_BUDGET_S = {"cpu": 120.0, "cuda": 60.0}
PAUSE_S = 0.15


class GenerationTimeout(RuntimeError):
    """Raised when generation would exceed, or has exceeded, its time budget."""


def split_sentences(text):
    """Split on sentence-ending punctuation, keeping the punctuation. Never returns empty pieces."""
    parts = re.split(r"(?<=[.!?…。！？])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def estimate_seconds(text, device):
    return len(text) * SECONDS_PER_CHAR.get(device, SECONDS_PER_CHAR["cpu"])


def synthesize(tts, text, speaker_wav, language, device="cpu", budget_s=None, progress=None, clock=time.monotonic):
    """Return (audio, sample_rate). `tts` is a coqui TTS object (anything with .tts() and
    .synthesizer.output_sample_rate works, which keeps this testable without the model)."""
    budget_s = DEFAULT_BUDGET_S.get(device, 120.0) if budget_s is None else budget_s
    estimate = estimate_seconds(text, device)
    if estimate > budget_s:
        raise GenerationTimeout(f"This text would take about {estimate:.0f} s on {device}, over the "
                                f"{budget_s:.0f} s limit. Please shorten it.")
    sentences = split_sentences(text)
    sr = tts.synthesizer.output_sample_rate
    pause = np.zeros(int(PAUSE_S * sr), dtype=np.float32)
    start = clock()
    pieces = []
    for k, sentence in enumerate(sentences):
        if clock() - start > budget_s:
            raise GenerationTimeout(f"Generation stopped after {budget_s:.0f} s "
                                    f"({k} of {len(sentences)} sentences done). Please shorten the text.")
        if progress:
            progress(k / len(sentences), f"Speaking sentence {k + 1} of {len(sentences)}")
        wav = tts.tts(text=sentence, speaker_wav=speaker_wav, language=language, split_sentences=False)
        if pieces:
            pieces.append(pause)
        pieces.append(np.asarray(wav, dtype=np.float32))
    return np.concatenate(pieces), sr
