"""Mark cloned speech as AI-generated, and check for the mark.

Two layers:
  1. AudioSeal (Meta, MIT licence): an inaudible neural watermark added to the waveform,
     carrying a 16-bit ID. A separate detector model finds it, even after some editing.
  2. WAV metadata: title/comment/software tags saying the audio is AI-generated.
     Easy to read, but also easy to strip, so it only backs up the watermark.
"""
import os

# AudioSeal 0.2 uses torch.compile, which needs a C++ compiler (not present on a default
# Windows install). Compilation only makes it faster, so switch it off.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import librosa
import numpy as np
import soundfile as sf
import torch
from audioseal import AudioSeal

MODEL_SR = 16000  # AudioSeal 16-bit models expect 16 kHz input
PROJECT_ID = 0b0101011001000011  # 16-bit message: "VC" in ASCII, identifies this studio
_generator = None
_detector = None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _models():
    """Load the AudioSeal generator and detector once, on the same device as the cloning model."""
    global _generator, _detector
    if _generator is None:
        _generator = AudioSeal.load_generator("audioseal_wm_16bits").eval().to(_device())
        _detector = AudioSeal.load_detector("audioseal_detector_16bits").eval().to(_device())
    return _generator, _detector


def _bits(value):
    return torch.tensor([[(value >> (15 - i)) & 1 for i in range(16)]])


def _to_16k(y, sr):
    y = np.asarray(y, dtype=np.float32)
    return y if sr == MODEL_SR else librosa.resample(y, orig_sr=sr, target_sr=MODEL_SR)


def embed(y, sr):
    """Return y with the inaudible watermark added (y: mono float array at any sample rate).

    AudioSeal works at 16 kHz and does not resample by itself (0.2+). The watermark is made
    from a 16 kHz copy, then upsampled and added to the original, so the clone keeps its
    full sample rate.
    """
    gen, _ = _models()
    x16 = torch.from_numpy(_to_16k(y, sr)).view(1, 1, -1).to(_device())
    with torch.no_grad():
        wm16 = gen.get_watermark(x16, message=_bits(PROJECT_ID).to(_device())).squeeze().cpu().numpy()
    wm = wm16 if sr == MODEL_SR else librosa.resample(wm16, orig_sr=MODEL_SR, target_sr=sr)
    n = min(len(y), len(wm))
    out = np.asarray(y, dtype=np.float32).copy()
    out[:n] += wm[:n]
    return np.clip(out, -1, 1)


def detect(y, sr):
    """Probability that y carries the watermark, and whether the 16-bit ID matches this studio."""
    _, det = _models()
    x16 = torch.from_numpy(_to_16k(y, sr)).view(1, 1, -1).to(_device())
    with torch.no_grad():
        prob, msg = det.detect_watermark(x16)
    bits = msg.squeeze().int().cpu().tolist()
    value = sum(b << (15 - i) for i, b in enumerate(bits))
    return float(prob), value == PROJECT_ID


def save_tagged(path, y, sr, model_name="Chatterbox"):
    """Write a WAV (or, for a .mp3 path, an MP3) with metadata tags that say it is AI-generated.
    The watermark survives MP3 encoding (see week4/evaluate_watermark.py)."""
    if str(path).lower().endswith(".mp3"):
        fmt = {"format": "MP3", "subtype": "MPEG_LAYER_III", "compression_level": 0.6}
    else:
        fmt = {"subtype": "PCM_16"}
    with sf.SoundFile(path, "w", samplerate=sr, channels=1, **fmt) as f:
        f.title = "AI-generated voice clone"
        f.comment = f"Synthetic speech made with {model_name}. Contains an AudioSeal watermark (ID {PROJECT_ID})."
        f.software = "Voice Cloning Studio (Tinkering Lab Winter Projects 2026)"
        f.write(y)


def read_tags(path):
    with sf.SoundFile(path) as f:
        return {"title": f.title, "comment": f.comment, "software": f.software}
