import csv
import wave
import torch
import time
from datetime import datetime
from pathlib import Path
from TTS.api import TTS

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "dataset"
OUTPUTS = BASE_DIR / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# Select GPU or CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Find available reference recordings
speakers = sorted(DATASET.glob("*.wav"))

if not speakers:
    raise FileNotFoundError("No WAV files found in dataset.")

 
print("Loading XTTS-v2 model...")

tts = TTS(
    "tts_models/multilingual/multi-dataset/xtts_v2"
).to(device)

while True:

    print("\nAvailable speakers:")

    for i, speaker in enumerate(speakers, start=1):
        print(f"{i}. {speaker.stem}")

    choice = input("Select speaker number or type exit: ")

    if choice.lower() == "exit":
        break

    if not choice.isdigit() or not 1 <= int(choice) <= len(speakers):
        print("Invalid speaker selection.")
        continue

    selected_speaker = speakers[int(choice) - 1]

    text = input("Enter text to generate: ").strip()

    if not text:
        print("Text cannot be empty.")
        continue

    language = input("Enter language (en/hi): ").strip().lower()

    if language not in ["en", "hi"]:
        print("Invalid language.")
        continue

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_file = OUTPUTS / (
        f"{selected_speaker.stem}_{language}_{timestamp}.wav"
    )

    start_time = time.perf_counter()

    tts.tts_to_file(
        text=text,
        speaker_wav=str(selected_speaker),
        language=language,
        file_path=str(output_file)
    )

    elapsed_time = time.perf_counter() - start_time
    with wave.open(str(output_file), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()

    rtf = elapsed_time / duration
    csv_file = OUTPUTS / "experiment_results.csv"

    new_file = not csv_file.exists()

    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow([
                "Timestamp",
                "Speaker",
                "Language",
                "Text",
                "Inference_Time",
                "Audio_Duration",
                "RTF"
            ])

        writer.writerow([
            timestamp,
            selected_speaker.stem,
            language,
            text,
            round(elapsed_time, 3),
            round(duration, 3),
            round(rtf, 3)
        ])

    print("Experiment results saved to CSV!")

    print(f"Audio duration: {duration:.2f} seconds")
    print(f"Real-Time Factor: {rtf:.3f}")

    print("\nVoice cloning successful!")
    print("Speaker:", selected_speaker.stem)
    print("Language:", language)
    print(f"Inference time: {elapsed_time:.2f} seconds")
    print("Saved at:", output_file)
