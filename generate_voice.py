import os
import torch
from TTS.api import TTS

# Select the available device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
# Store the model globally so it can be reused
tts = None

def load_model():
    global tts
    # Load XTTS-v2 only if it hasn't been loaded already
    if tts is None:
        print("\nLoading XTTS-v2 model...")
        tts = TTS(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2"
        ).to(device)
        print("XTTS-v2 loaded successfully!")
    return tts


def generate_voice(text, speaker_audio, language="en"):
    # Check whether the reference audio exists
    if not os.path.exists(speaker_audio):
        raise FileNotFoundError("Reference audio not found!")
    # Load the model if it hasn't been loaded yet
    model = load_model()
    # Create output directory if it doesn't exist
    os.makedirs("outputs", exist_ok=True)
    # Generate a speech output filename
    output_path = "outputs/generated_voice.wav"
    print("\nGenerating speech...")
    # Generate speech using the reference speaker's voice
    model.tts_to_file(
        text=text,
        speaker_wav=speaker_audio,
        language=language,
        file_path=output_path
    )
    print("\nSpeech generated successfully!")
    print("Saved at:", output_path)
    # Return the generated audio path for the frontend
    return output_path


# Run independently when this file is executed directly
if __name__ == "__main__":
    speaker_audio = "Audio_Samples/processed_voice.wav"
    text = (
        "Hello! This is my first voice cloning project. "
        "I am using artificial intelligence to generate "
        "speech that resembles my own voice."
    )
    generate_voice(text, speaker_audio)
