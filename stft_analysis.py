# here we are writing code for stft part of project.

import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

#Create output folder
os.makedirs("output", exist_ok=True)

#Load audio
audio,sr = librosa.load("sample.wav",sr=None)

# STFT parameters
n_fft = 1024
hop_length = 256
win_length =1024

# Calculate STFT
D = librosa.stft(
    audio,
    n_fft = n_fft,
    hop_length = hop_length,
    win_length = win_length,
    window = "hann"
)

# Calculate magnitude
magnitude = np.abs(D)

#Convert magnitude to decibels
S_db = librosa.amplitude_to_db(magnitude,ref=np.max)

# Print STFT information
print("STFT ANALYSIS")
print("Sampling Rate:",sr,"Hz")
print("FFT Size:",n_fft)
print("Hop Length:",hop_length)
print("Window Length:",win_length)  
print("STFT matrix shape:",D.shape)
print("Number of frequency bins", D.shape[0])
print("Number of time frames:",D.shape[1])

# Plot spectrogram
plt.figure(figsize=(12,5))
librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="hz",
    cmap="magma"
)


plt.colorbar(format="%+2.0f db")
plt.title("STFT spectrogram of my voice")
plt.xlabel("Time(seconds)")
plt.ylabel("Frequency(Hz)")

#save graph
plt.tight_layout()
plt.savefig("output/stft_spectrogram.png",dpi=300)

#save numerical report 
summary = f"""
STFT ANALYSIS REPORT
====================

Sampling Rate: {sr} Hz
FFT Size: {n_fft}
Hop Length: {hop_length}
Window Length: {win_length}

STFT Matrix Shape: {D.shape}
Number of Frequency Bins: {D.shape[0]}
Number of Time Frames: {D.shape[1]}

Window Duration: {win_length / sr:.6f} seconds
Hop Duration: {hop_length / sr:.6f} seconds
Frequency Resolution: {sr / n_fft:.4f} Hz
"""

with open("output/stft_summary.txt", "w") as file:
    file.write(summary)

print("STFT graph and report saved successfully!")

plt.show()


