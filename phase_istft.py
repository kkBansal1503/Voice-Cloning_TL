# Using inverse stft to reconstruct audio

import os
import librosa
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt


# create outpiut folder
os.makedirs("output",exist_ok=True)


#Load the original audio
audio,sr = librosa.load("sample.wav",sr=None)

# STFT parameters (same as our previous analysis)
n_fft = 1024
hop_length = 256
win_length = 1024

#Calculate STFT 
D = librosa.stft(
    audio,
    n_fft = n_fft,
    hop_length = hop_length,
    win_length = win_length,
    window = "hann"
)
# EXtract magnitude and phase
magnitude = np.abs(D)
phase = np.angle(D)

print("PHASE ANALYSIS")
print("STFT shape:",magnitude.shape)
print("Phase shape:",phase.shape)

print("minimum phase:", np.min(phase))
print("maximum phase:", np.max(phase))

# Reconstruct audio using original complex STFT
reconstructed_audio = librosa.istft(
    D,
    hop_length = hop_length,
    win_length = win_length,
    window ="hann",
    length =len(audio)
)
# calculate reconstruction error
error = audio - reconstructed_audio

max_error = np.max(np.abs(error))
rmse = np.sqrt(np.mean(error**2))

print("\nReconstruction results")
print("Original Audio Length:",len(reconstructed_audio))
print("Maximum absolute error:",max_error)
print("RMSE:",rmse)

# Save reconstructed audio 
sf.write(
    "output/reconstructed_audio.wav",
    reconstructed_audio,
    sr
)

# Plot original and reconstructed waveforms
time = np.arange(len(audio))/sr
plt.figure(figsize=(12,7))

plt.subplot(2,1,1)
plt.plot(time,audio)
plt.title("original audio")
plt.xlabel("Time(seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.subplot(2,1,2)
plt.plot(time,reconstructed_audio)
plt.title("Recomstructed audio")
plt.xlabel("Time(seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()

plt.savefig(
    "output/istft_comparison.png",
    dpi=300
)

plt.show()

print("\nReconstructed audio and comparison graph saved!")