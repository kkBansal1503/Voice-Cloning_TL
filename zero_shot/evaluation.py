import csv
import torch
import torchaudio
import torch.nn.functional as F

from pathlib import Path
from functools import lru_cache
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET = BASE_DIR / "dataset"
OUTPUTS = BASE_DIR / "outputs"

device = "cpu"


# Load speaker recognition model only once
@lru_cache(maxsize=1)
def load_encoder():

    print("Loading ECAPA-TDNN model...")

    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(BASE_DIR / "checkpoints" / "ecapa"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY
    )

    return encoder


# Extract speaker embedding
def get_embedding(audio_path):

    waveform, sr = torchaudio.load(str(audio_path))

    # Convert to mono
    waveform = waveform.mean(dim=0, keepdim=True)

    # Resample to 16 kHz
    if sr != 16000:

        waveform = torchaudio.functional.resample(
            waveform, sr, 16000
        )

    encoder = load_encoder()

    with torch.inference_mode():

        embedding = encoder.encode_batch(
            waveform.to(device)
        )

    return embedding.flatten()


# Compare two speaker embeddings
def calculate_similarity(original_path, cloned_path):

    original = get_embedding(original_path)
    cloned = get_embedding(cloned_path)

    similarity = F.cosine_similarity(
        original, cloned, dim=0
    ).item()

    return similarity


# Batch evaluation
def evaluate_all():

    original = get_embedding(
        DATASET / "reference.wav"
    )

    results = []

    for audio_file in sorted(
        OUTPUTS.glob("reference_*.wav")
    ):

        cloned = get_embedding(audio_file)

        similarity = F.cosine_similarity(
            original, cloned, dim=0
        ).item()

        results.append([
            audio_file.name,
            round(similarity, 4)
        ])

        print("\nAudio:", audio_file.name)
        print(f"Cosine Similarity: {similarity:.4f}")

    OUTPUTS.mkdir(exist_ok=True)

    csv_path = OUTPUTS / "similarity_results.csv"

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Audio_File",
            "Cosine_Similarity"
        ])

        writer.writerows(results)

    print("\nEvaluation results saved:", csv_path)


if __name__ == "__main__":

    evaluate_all()