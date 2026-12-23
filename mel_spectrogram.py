#This code is part of Mel spectrogram
import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

#Create output folder
os.makedirs("output", exist_ok=True)

#Load audio
audio,sr = librosa.load("sample.wav", sr=None)

# parameters
n_fft =1024
hop_length = 256
win_length = 1024
n_mels = 80

# calculate mel spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft = n_fft,
    hop_length = hop_length,
    win_length = win_length ,
    window = "hann",
    n_mels = n_mels,
    fmin=0,
    fmax=sr/2,
    power = 2.0
)

# Convert  power spectrogram to decibels
mel_spec_db = librosa.power_to_db(
    mel_spec,
    ref = np.max
)

#Print information
print("MEL SPECTROGRAM ANALYSIS")
print("Sampling Rate:", sr, "Hz")
print("FFT Size:", n_fft)
print("Hop Length:", hop_length)
print("Number of Mel Filters:", n_mels)
print("Mel Spectrogram Shape:", mel_spec.shape)
print("Number of Time Frames:", mel_spec.shape[1])

# Plot mel spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_spec_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="mel",
    cmap="magma"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram of My Voice")
plt.xlabel("Time (seconds)")
plt.ylabel("Mel Frequency")

plt.tight_layout()


# Save graph
plt.savefig("output/mel_spectrogram.png", dpi=300)

# Save summary
summary = f"""
MEL SPECTROGRAM ANALYSIS REPORT
===============================

Sampling Rate: {sr} Hz
FFT Size: {n_fft}
Hop Length: {hop_length}
Window Length: {win_length}
Number of Mel Filters: {n_mels}

Mel Spectrogram Shape: {mel_spec.shape}
Number of Time Frames: {mel_spec.shape[1]}
"""

with open("output/mel_summary.txt", "w") as file:
    file.write(summary)

print("Mel Spectrogram graph and report saved successfully!")

plt.show()



# COMPARE MEL POWER AND LOG-MEL VALUES


# Compare Mel power and Log-Mel values

print("\nMEL vs LOG-MEL COMPARISON")

print("Mel Spectrogram:")
print("Minimum:", np.min(mel_spec))
print("Maximum:", np.max(mel_spec))

print("\nLog-Mel Spectrogram:")
print("Minimum:", np.min(mel_spec_db))
print("Maximum:", np.max(mel_spec_db))

# Save Log-Mel data for future experiments
np.save("output/log_mel_spectrogram.npy", mel_spec_db)

print("\nLog-Mel data saved successfully!")




