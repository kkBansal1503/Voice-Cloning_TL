import gc
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

os.environ["COQUI_TOS_AGREED"] = "1"

from TTS.api import TTS
from src.visualizer import standardize_to_wav, load_and_prepare_audio


XTTS_SAMPLE_RATE = 24000


class VoiceClonerEngine:
    """Lazy-loaded XTTS-v2 wrapper for zero-shot synthesis and embedding similarity."""

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self._tts = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        self._tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        self._model = self._tts.synthesizer.tts_model

    def synthesize(
        self,
        reference_audio_path: str,
        text: str,
        out_wav_path: str,
        language: str = "en",
        temperature: float = 0.65,
    ) -> dict:
        self.load()

        out_path = Path(out_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clean_ref_wav = str(out_path.with_name(f"{out_path.stem}_ref_clean.wav"))

        # Standardize & validate reference audio before GPU inference
        standardize_to_wav(reference_audio_path, clean_ref_wav)
        _, _, ref_active_dur = load_and_prepare_audio(clean_ref_wav)

        t0 = time.perf_counter()
        with torch.inference_mode():
            gpt_cond_latent, speaker_embedding = self._model.get_conditioning_latents(
                audio_path=[clean_ref_wav]
            )
            t_embed = time.perf_counter() - t0

            t1 = time.perf_counter()
            result = self._model.inference(
                text=text,
                language=language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=float(temperature),
            )
            t_synth = time.perf_counter() - t1

            wav = np.asarray(result["wav"], dtype=np.float32)
            sf.write(str(out_path), wav, XTTS_SAMPLE_RATE)

            # Re-extract speaker embedding from cloned clip to measure similarity
            _, cloned_embedding = self._model.get_conditioning_latents(
                audio_path=[str(out_path)]
            )
            cos_sim = float(
                F.cosine_similarity(
                    speaker_embedding.reshape(-1),
                    cloned_embedding.reshape(-1),
                    dim=0,
                ).item()
            )

        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        return {
            "clean_ref_wav": clean_ref_wav,
            "cloned_wav": str(out_path),
            "ref_active_dur": ref_active_dur,
            "embed_time_s": t_embed,
            "synth_time_s": t_synth,
            "cosine_similarity": cos_sim,
            "device": self.device,
        }