import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
import noisereduce as nr
import soundfile as sf

def preprocess_audio(audio_path):
    # Check whether the input audio file exists
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    # Load audio as mono and resample it to 24000 Hz
    audio, sr = librosa.load(
        audio_path,
        sr=24000,
        mono=True
    )
    print("Original Audio Loaded")
    print("Sampling Rate:", sr)
    print("Duration:", len(audio) / sr)
    # Remove background noise from the audio
    audio_denoised = nr.reduce_noise(
        y=audio,
        sr=sr
    )
    print("Noise reduction completed!")
    # Remove silent sections from the beginning and end
    audio_trimmed, trim_indices = librosa.effects.trim(
        audio_denoised,
        top_db=25
    )
    print("Silence trimming completed!")
    print("Original Samples:", len(audio))
    print("Trimmed Samples:", len(audio_trimmed))
    # Normalize audio amplitude to maintain a consistent volume
    audio_normalized = librosa.util.normalize(
        audio_trimmed
    )
    print("Normalization completed!")
    # Create directories for saving output files
    os.makedirs("Audio_Samples", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    # Save the processed audio
    output_path = "Audio_Samples/processed_voice.wav"
    sf.write(
        output_path,
        audio_normalized,
        sr
    )
    print("Processed audio saved at:", output_path)
    # Generate time values for original and processed audio
    original_time = np.arange(len(audio)) / sr
    processed_time = np.arange(len(audio_normalized)) / sr
    # Plot original and processed waveforms for comparison
    plt.figure(figsize=(14, 8))
    plt.subplot(2, 1, 1)
    plt.plot(original_time, audio)
    plt.title("Original Audio")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.subplot(2, 1, 2)
    plt.plot(processed_time, audio_normalized)
    plt.title("Processed Audio")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.tight_layout()
    # Save the waveform comparison plot
    comparison_path = "outputs/preprocessing_comparison.png"
    plt.savefig(comparison_path)
    plt.close()
    print("\nAudio preprocessing completed successfully!")
    # Return paths required by the frontend
    return output_path, comparison_path

# Run preprocessing independently when this file is executed
if __name__ == "__main__":
    processed_audio, comparison_plot = preprocess_audio(
        "Audio_Samples/my_voice.wav"
    )