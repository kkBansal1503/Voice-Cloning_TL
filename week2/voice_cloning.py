
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
import time
import csv
from pathlib import Path

from openvoice.api import ToneColorConverter
from openvoice import se_extractor
from melo.api import TTS


# ================= CONFIGURATION =================

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

ROOT = Path("/content/OpenVoice")
DRIVE_ROOT = Path("/content/drive/MyDrive/Voice-Cloning")

CHECKPOINT_DIR = ROOT / "checkpoints_v2"
CONVERTER_DIR = CHECKPOINT_DIR / "converter"

AUDIO_DIR = DRIVE_ROOT / "audio_samples"
OUTPUT_DIR = DRIVE_ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGE = "EN"
SPEAKER = "EN_INDIA"
SPEED = 0.9

REFERENCE_AUDIO = AUDIO_DIR / "reference_long.wav"

TEXT = (
    "Hello, this is my first voice cloning experiment. "
    "I am building a voice cloning and speech synthesis "
    "studio using artificial intelligence."
)


# ================= MODEL LOADING =================

def load_models(language="EN"):

    print("\nLoading OpenVoice V2...")

    converter = ToneColorConverter(
        str(CONVERTER_DIR / "config.json"),
        device=DEVICE
    )

    converter.load_ckpt(
        str(CONVERTER_DIR / "checkpoint.pth")
    )

    print("\nLoading MeloTTS...")

    tts_model = TTS(
        language=language,
        device=DEVICE
    )

    print("Models loaded successfully.")
    print("Available speakers:", tts_model.hps.data.spk2id)

    return converter, tts_model


# ================= SPEAKER EMBEDDINGS =================

def extract_embedding(audio_path, converter):

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    embedding, _ = se_extractor.get_se(
        str(audio_path),
        converter,
        vad=True
    )

    return embedding


def load_source_embedding(speaker):

    filename = speaker.lower().replace("_", "-") + ".pth"

    embedding_path = (
        CHECKPOINT_DIR
        / "base_speakers"
        / "ses"
        / filename
    )

    return torch.load(
        str(embedding_path),
        map_location=DEVICE
    )


# ================= BASE SPEECH =================

def generate_base_speech(
    text, tts_model, speaker, speed, output_path
):

    speaker_ids = tts_model.hps.data.spk2id

    if speaker not in speaker_ids:
        raise ValueError(f"Invalid speaker: {speaker}")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    if speed <= 0:
        raise ValueError("Speed must be positive.")

    print("\nGenerating base speech...")

    tts_model.tts_to_file(
        text,
        speaker_ids[speaker],
        str(output_path),
        speed=speed
    )

    return output_path


# ================= VOICE CLONING =================

def clone_voice(
    text,
    reference_audio,
    converter,
    tts_model,
    speaker="EN_INDIA",
    speed=0.9,
    experiment_name="experiment"
):

    start_time = time.time()

    print("\nExtracting target speaker embedding...")

    target_se = extract_embedding(
        reference_audio,
        converter
    )

    source_se = load_source_embedding(speaker)

    print("Target embedding:", target_se.shape)
    print("Source embedding:", source_se.shape)

    base_audio = OUTPUT_DIR / (
        f"base_speech_{experiment_name}.wav"
    )

    cloned_audio = OUTPUT_DIR / (
        f"cloned_voice_{experiment_name}.wav"
    )

    generate_base_speech(
        text,
        tts_model,
        speaker,
        speed,
        base_audio
    )

    print("\nPerforming tone colour conversion...")

    converter.convert(
        audio_src_path=str(base_audio),
        src_se=source_se,
        tgt_se=target_se,
        output_path=str(cloned_audio),
        message="@MyShell"
    )

    elapsed = time.time() - start_time

    print("\nVOICE CLONING COMPLETED")
    print("Device:", DEVICE)
    print("Base speech:", base_audio)
    print("Cloned speech:", cloned_audio)
    print(f"Inference time: {elapsed:.2f} seconds")

    return {
        "base_audio": base_audio,
        "cloned_audio": cloned_audio,
        "target_embedding": target_se,
        "inference_time": elapsed
    }


# ================= EVALUATION =================

def cosine_similarity(embedding1, embedding2):

    return F.cosine_similarity(
        embedding1.reshape(1, -1),
        embedding2.reshape(1, -1),
        dim=1
    ).item()


def evaluate_similarity(
    result,
    converter,
    experiment_name="experiment"
):

    print("\nEvaluating speaker similarity...")

    target_se = result["target_embedding"]

    base_se = extract_embedding(
        result["base_audio"],
        converter
    )

    cloned_se = extract_embedding(
        result["cloned_audio"],
        converter
    )

    scores = {
        "Reference vs Base":
            cosine_similarity(target_se, base_se),

        "Reference vs Cloned":
            cosine_similarity(target_se, cloned_se),

        "Base vs Cloned":
            cosine_similarity(base_se, cloned_se)
    }

    scores["Similarity improvement"] = (
        scores["Reference vs Cloned"]
        - scores["Reference vs Base"]
    )

    for name, score in scores.items():
        print(f"{name}: {score:.4f}")

    csv_path = OUTPUT_DIR / (
        f"speaker_similarity_{experiment_name}.csv"
    )

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["Comparison", "Cosine Similarity"])

        for name, score in scores.items():
            writer.writerow([name, score])

    print("Evaluation saved:", csv_path)

    return scores



# ================= MAIN PIPELINE =================

def main():

    start_time = time.time()

    dataset_dir = AUDIO_DIR / "cmu_arctic"
    speakers = ["bdl", "slt", "clb", "rms"]

    # Load both models only once
    converter, tts_model = load_models(LANGUAGE)

    all_results = []

    for speaker_id in speakers:

        print("\n" + "=" * 60)
        print(f"TESTING SPEAKER: {speaker_id.upper()}")
        print("=" * 60)

        reference_audio = (
            dataset_dir / speaker_id / "reference.wav"
        )

        evaluation_audio = (
            dataset_dir / speaker_id / "evaluation.wav"
        )

        experiment_name = f"arctic_{speaker_id}"

        # Perform zero-shot voice cloning
        result = clone_voice(
            text=TEXT,
            reference_audio=reference_audio,
            converter=converter,
            tts_model=tts_model,
            speaker=SPEAKER,
            speed=SPEED,
            experiment_name=experiment_name
        )

        # Evaluate using separate recordings
        print("\nEvaluating with held-out audio...")

        evaluation_se = extract_embedding(
            evaluation_audio, converter
        )

        base_se = extract_embedding(
            result["base_audio"], converter
        )

        cloned_se = extract_embedding(
            result["cloned_audio"], converter
        )

        reference_se = result["target_embedding"]

        genuine_similarity = cosine_similarity(
            reference_se, evaluation_se
        )

        base_similarity = cosine_similarity(
            evaluation_se, base_se
        )

        cloned_similarity = cosine_similarity(
            evaluation_se, cloned_se
        )

        improvement = (
            cloned_similarity - base_similarity
        )

        speaker_result = {
            "Speaker": speaker_id.upper(),
            "Genuine Similarity": round(genuine_similarity, 4),
            "Base Similarity": round(base_similarity, 4),
            "Cloned Similarity": round(cloned_similarity, 4),
            "Improvement": round(improvement, 4),
            "Inference Time (s)": round(
                result["inference_time"], 2
            )
        }

        all_results.append(speaker_result)

        for name, value in speaker_result.items():
            print(f"{name}: {value}")

    # Save combined evaluation results

    csv_path = OUTPUT_DIR / "arctic_evaluation.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n" + "=" * 60)
    print("MULTI-SPEAKER EVALUATION COMPLETED")
    print("=" * 60)

    mean_base = sum(
        r["Base Similarity"] for r in all_results
    ) / len(all_results)

    mean_cloned = sum(
        r["Cloned Similarity"] for r in all_results
    ) / len(all_results)

    print(f"Mean base similarity: {mean_base:.4f}")
    print(f"Mean cloned similarity: {mean_cloned:.4f}")
    print(f"Mean improvement: {mean_cloned - mean_base:+.4f}")

    print("Results saved:", csv_path)

    print(
        f"Total execution time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()

