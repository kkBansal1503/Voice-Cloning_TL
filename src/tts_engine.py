import os

import soundfile as sf
import torch
import torchaudio
from TTS.api import TTS


# Patch torchaudio.load to use soundfile instead of torchcodec/FFmpeg.
# Must run before any TTS call, because XTTS calls torchaudio.load internally.
def _load_with_soundfile(path, *args, **kwargs):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data).T.contiguous(), sr  # (channels, samples), sample_rate


torchaudio.load = _load_with_soundfile


device = "cuda" if torch.cuda.is_available() else "cpu"

tts = TTS(
    "tts_models/multilingual/multi-dataset/xtts_v2"
).to(device)

print("Model loaded successfully")
print("Device:", device)


def generate_voice(text, reference_audio, output_path):

    if not os.path.exists(reference_audio):
        raise FileNotFoundError(
            f"Reference audio not found: {reference_audio}"
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with torch.no_grad():
        tts.tts_to_file(
            text=text,
            speaker_wav=reference_audio,
            language="en",
            file_path=output_path
        )

    print("Audio saved successfully:", output_path)

    return output_path