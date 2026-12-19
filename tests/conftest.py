"""Make the week folders importable and provide small synthetic audio files."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
for folder in ("week1", "week2", "week3", "week4", "experiments"):  # command-line scripts; shared code is the voiceclone package
    sys.path.insert(0, str(ROOT / folder))

SR = 16000


def speech_like(seconds, sr=SR, f0=150.0, gap_every=1.0, gap=0.15, seed=0):
    """A harmonic tone with short pauses: enough like voiced speech for level and silence checks."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6)) * 0.2
    y += 0.002 * rng.standard_normal(t.size)
    y[(t % gap_every) > (gap_every - gap)] *= 0.001  # pauses
    return y.astype(np.float32)


@pytest.fixture
def wav(tmp_path):
    """Write audio to a temporary WAV and return its path."""
    def _write(y, sr=SR, name="clip.wav", channels=1):
        data = np.stack([y] * channels, axis=1) if channels > 1 else y
        path = tmp_path / name
        sf.write(path, data, sr)
        return str(path)
    return _write
