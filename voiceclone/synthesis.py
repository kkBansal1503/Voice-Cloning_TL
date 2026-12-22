"""Sentence-by-sentence synthesis with Chatterbox, within a time budget (audit H7).

A running model call cannot be stopped safely from Python, so the timeout is cooperative:
  1. before starting, text that would clearly take longer than the budget is refused, using a
     measured speed for the device;
  2. the text is generated one sentence at a time, and generation stops between sentences
     once the budget is used up.
"""
import re
import time

import numpy as np

# Chatterbox speed, measured: on this project's 16-thread CPU, 77 characters took 21.4 s and 127
# characters 50.1 s (0.28-0.39 s per character; the slower figure, rounded up, is used). On a Kaggle
# T4 GPU, about 3.6 s for a 45-character sentence (0.08 s per character).
# The CPU budget is 180 s so the 400-character limit still fits (400 x 0.40 = 160 s).
SECONDS_PER_CHAR = {"cpu": 0.40, "cuda": 0.08}
DEFAULT_BUDGET_S = {"cpu": 180.0, "cuda": 60.0}
PAUSE_S = 0.15


class GenerationTimeout(RuntimeError):
    """Raised when generation would exceed, or has exceeded, its time budget."""


class ChatterboxVoice:
    """Thin wrapper around chatterbox.tts.ChatterboxTTS (Resemble AI, MIT licence).

    The voice is prepared once per request from the reference file, then each sentence is spoken.
    `expressiveness` is Chatterbox's `exaggeration` (0.5 = its default, the setting benchmarked in
    experiments/README.md). Above 0.5 the model's own advice is to lower `cfg_weight` as well, which
    slows the pace a little and keeps very expressive speech stable; this wrapper does that linearly
    (0.5 at expressiveness 0.5, 0.3 at 1.0). Chatterbox adds its own inaudible Perth watermark."""

    def __init__(self, model):
        self.model = model
        self.sample_rate = model.sr
        self.expressiveness = 0.5

    def set_voice(self, reference_path, expressiveness=0.5):
        self.expressiveness = float(expressiveness)
        self.model.prepare_conditionals(str(reference_path), exaggeration=self.expressiveness)

    def speak(self, sentence):
        e = self.expressiveness
        cfg = 0.5 if e <= 0.5 else 0.5 - (e - 0.5) * 0.4
        return self.model.generate(sentence, exaggeration=e, cfg_weight=cfg).squeeze(0).cpu().numpy()


def split_sentences(text):
    """Split on sentence-ending punctuation, keeping the punctuation. Never returns empty pieces."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def estimate_seconds(text, device):
    return len(text) * SECONDS_PER_CHAR.get(device, SECONDS_PER_CHAR["cpu"])


def synthesize(voice, text, device="cpu", budget_s=None, progress=None, clock=time.monotonic):
    """Return (audio, sample_rate). `voice` must already be set to the speaker (set_voice); any
    object with .speak(sentence) and .sample_rate works, which keeps this testable without the model."""
    budget_s = DEFAULT_BUDGET_S.get(device, DEFAULT_BUDGET_S["cpu"]) if budget_s is None else budget_s
    estimate = estimate_seconds(text, device)
    if estimate > budget_s:
        raise GenerationTimeout(f"This text would take about {estimate:.0f} s on {device}, over the "
                                f"{budget_s:.0f} s limit. Please shorten it.")
    sentences = split_sentences(text)
    sr = voice.sample_rate
    pause = np.zeros(int(PAUSE_S * sr), dtype=np.float32)
    start = clock()
    pieces = []
    for k, sentence in enumerate(sentences):
        if clock() - start > budget_s:
            raise GenerationTimeout(f"Generation stopped after {budget_s:.0f} s "
                                    f"({k} of {len(sentences)} sentences done). Please shorten the text.")
        if progress:
            progress(k / len(sentences), f"Speaking sentence {k + 1} of {len(sentences)}")
        wav = voice.speak(sentence)
        if pieces:
            pieces.append(pause)
        pieces.append(np.asarray(wav, dtype=np.float32))
    return np.concatenate(pieces), sr
