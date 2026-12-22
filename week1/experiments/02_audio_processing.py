import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf

# Path to the audio file
audio_path = "audio_samples/my_voice.wav"

# Load audio with original sampling rate and channels
audio, sr = librosa.load(
    audio_path,
    sr=None,
    mono=False
)

# Display audio information
print("Sampling rate:", sr, "Hz")
print("Audio shape:", audio.shape)
print("Data type:", audio.dtype)
print("Duration:", audio.shape[-1] / sr, "seconds")
print("Minimum amplitude:", np.min(audio))
print("Maximum amplitude:", np.max(audio))

# Display original file information
print("\nFile information:")
print(sf.info(audio_path))

# Convert to mono for visualization
mono_audio = librosa.to_mono(audio)

# Plot waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(mono_audio, sr=sr)

plt.title("My Voice - Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()

plt.show()
