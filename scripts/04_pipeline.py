import sys
import re
import numpy as np
import torch
import librosa
import soundfile as sf
from TTS.api import TTS

TARGET_SR = 22050
MAX_SECONDS = 15
OUT_SR = 24000  # XTTS output rate
_tts = None


def get_model():
    global _tts
    if _tts is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _tts


def preprocess_reference(ref_path, out_path="samples/_ref_clean.wav"):
    """Resample, trim silence, cap length, normalize. No noise reduction (it hurt quality)."""
    y, sr = librosa.load(ref_path, sr=TARGET_SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    y = y[: MAX_SECONDS * sr]
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.9
    sf.write(out_path, y, sr)
    return out_path


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def clone_voice(ref_path, text, out_path="outputs/result.wav"):
    clean_ref = preprocess_reference(ref_path)
    sentences = split_sentences(text)
    tts = get_model()
    pause = np.zeros(int(0.3 * OUT_SR), dtype=np.float32)
    pieces = []
    for i, s in enumerate(sentences, 1):
        print(f"[{i}/{len(sentences)}] {s}")
        wav = tts.tts(text=s, speaker_wav=clean_ref, language="en")
        pieces.append(np.array(wav, dtype=np.float32))
        pieces.append(pause)
    audio = np.concatenate(pieces)
    sf.write(out_path, audio, OUT_SR)
    print(f"Saved {out_path}: {len(audio)/OUT_SR:.1f}s")
    return out_path


if __name__ == "__main__":
    ref = sys.argv[1] if len(sys.argv) > 1 else "samples/my_voice.wav"
    text = sys.argv[2] if len(sys.argv) > 2 else "Hello. This is a longer test. It is split into sentences."
    out = sys.argv[3] if len(sys.argv) > 3 else "outputs/result.wav"
    clone_voice(ref, text, out)