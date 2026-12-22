import csv
import torch
import torchaudio
import torch.nn.functional as F
from pathlib import Path
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "dataset"
OUTPUTS = BASE_DIR / "outputs"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load pretrained speaker recognition model
encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(BASE_DIR / "checkpoints" / "ecapa"),
    run_opts={"device": device},
    local_strategy=LocalStrategy.COPY
)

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

    with torch.inference_mode():
        embedding = encoder.encode_batch(waveform.to(device))

    return embedding.flatten()


# Original speaker embedding
original = get_embedding(DATASET / "reference.wav")

# Evaluate generated recordings
for audio_file in sorted(OUTPUTS.glob("reference_*.wav")):

    cloned = get_embedding(audio_file)

    similarity = F.cosine_similarity(
        original, cloned, dim=0
    ).item()

    print("\nAudio:", audio_file.name)
    print(f"Cosine Similarity: {similarity:.4f}")

results = []

for audio_file in sorted(OUTPUTS.glob("reference_*.wav")):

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

# Save evaluation results
csv_path = OUTPUTS / "similarity_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)
    writer.writerow(["Audio_File", "Cosine_Similarity"])
    writer.writerows(results)

print("\nEvaluation results saved:", csv_path)

