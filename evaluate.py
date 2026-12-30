import os
import re
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=UserWarning)

import librosa
import numpy as np
from faster_whisper import WhisperModel
from jiwer import wer
from resemblyzer import VoiceEncoder, preprocess_wav


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", "", text)
    return re.sub(r"\s+", " ", text)


def speaker_similarity(encoder: VoiceEncoder, ref_path: str, gen_path: str) -> float:
    ref_wav = preprocess_wav(ref_path)
    gen_wav = preprocess_wav(gen_path)
    ref_emb = encoder.embed_utterance(ref_wav)
    gen_emb = encoder.embed_utterance(gen_wav)
    denom = float(np.linalg.norm(ref_emb) * np.linalg.norm(gen_emb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(ref_emb, gen_emb) / denom)


def transcribe(asr: WhisperModel, audio_path: str) -> str:
    # Decode via librosa to 16 kHz mono float32 so PyAV metadata_errors mismatches do not fail.
    audio_16k, _ = librosa.load(audio_path, sr=16000, mono=True)
    if audio_16k.size == 0:
        return ""
    segments, _ = asr.transcribe(audio_16k.astype(np.float32), beam_size=5, language="en")
    return " ".join(seg.text.strip() for seg in segments).strip()


def evaluate_pair(label: str, ref_path: str, gen_path: str, target_text: str, encoder, asr):
    sim = speaker_similarity(encoder, ref_path, gen_path)
    hyp = transcribe(asr, gen_path)
    ref_norm = normalize_text(target_text)
    hyp_norm = normalize_text(hyp)
    error_rate = wer(ref_norm, hyp_norm) if ref_norm else 0.0

    y, sr = librosa.load(gen_path, sr=None, mono=True)
    duration = (len(y) / sr) if sr else 0.0
    peak = float(np.max(np.abs(y))) if len(y) else 0.0

    print(f"\n--- {label} ---")
    print(f"File:                {gen_path}")
    print(f"Duration:            {duration:.2f}s | Peak: {peak:.3f}")
    print(f"Speaker Similarity:  {sim:.4f} (higher is closer to reference)")
    print(f"WER:                 {error_rate:.4f} ({error_rate * 100:.1f}%, lower is better)")
    print(f"ASR Transcript:      {hyp}")


def prompt_path(label: str) -> str:
    while True:
        path = input(f"{label}: ").strip().strip('"').strip("'")
        if os.path.isfile(path):
            return path
        print(f"File not found: {path}. Please enter a valid WAV path.")


if __name__ == "__main__":
    ref_path = prompt_path("Enter reference WAV path")
    base_path = prompt_path("Enter Base XTTS-v2 WAV path")
    finetuned_path = prompt_path("Enter Fine-Tuned XTTS-v2 WAV path")
    target_text = input("Enter target prompt text: ").strip()

    print("\nLoading VoiceEncoder and Whisper (base.en)...")
    encoder = VoiceEncoder(device="cpu")
    asr = WhisperModel("base.en", device="cpu", compute_type="int8")

    evaluate_pair("Base XTTS-v2", ref_path, base_path, target_text, encoder, asr)
    evaluate_pair(
        "Fine-Tuned XTTS-v2 (8 epochs)",
        ref_path,
        finetuned_path,
        target_text,
        encoder,
        asr,
    )