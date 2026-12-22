import librosa
import numpy as np
import matplotlib.pyplot as plt

# Load the audio file 
audio, sr = librosa.load("sample.wav",sr=None)

# Calculate basic properties
duration = len(audio)/sr

print("Sampling Rate :", sr,"Hz")
print("Number of Samples:", len(audio))
print("Duration:",duration,"seconds")
print("Maximum Amplitude:", np.max(audio))
print("Minimum Amplitude:", np.min(audio))

#create time axis
time = np.arange(len(audio))/sr

#plot waveform
plt.figure(figsize=(12,4))
plt.plot(time,audio)

plt.xlabel("Time(second)")
plt.ylabel("Amplitude")
plt.title("Waveform of my Voice")
plt.grid()
plt.savefig("output/waveform.png", dpi=300)
plt.show()



import os

# Create output folder if it doesn't exist
os.makedirs("output", exist_ok=True)

# Prepare audio analysis report
summary = f"""
AUDIO ANALYSIS REPORT
=====================

Sampling Rate: {sr} Hz
Number of Samples: {len(audio)}
Duration: {duration:.4f} seconds

Maximum Amplitude: {np.max(audio)}
Minimum Amplitude: {np.min(audio)}
"""

# Save report
with open("output/audio_summary.txt", "w") as file:
    file.write(summary)

print("Audio summary saved successfully!")
