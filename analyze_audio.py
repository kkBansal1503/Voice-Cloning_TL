import argparse
from pathlib import Path

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf

# The folder this script lives in. All default paths are built from it, so the
# script finds its files no matter where it is run from (VS Code Run button,
# terminal, another folder).
BASE_DIR = Path(__file__).parent

# ---------------------------------------------------------------
# 0. Read the file path from the command line
# ---------------------------------------------------------------
# argparse reads the words typed after the script name, so you no longer
# have to edit the code to analyze a different file:
#   python analyze_audio.py                      -> data/my_voice.wav
#   python analyze_audio.py data/friend.wav      -> any other file
#   python analyze_audio.py --help               -> shows all options
parser = argparse.ArgumentParser(description="Plot waveform, FFT spectrum and Mel spectrogram")
parser.add_argument("audio", nargs="?", default=BASE_DIR / "data" / "my_voice.wav",
                    type=Path, help="path to the audio file (default: data/my_voice.wav)")
parser.add_argument("--out", type=Path, default=BASE_DIR / "audio_analysis.png",
                    help="where to save the plot (default: audio_analysis.png)")
parser.add_argument("--no-show", action="store_true",
                    help="do not open a plot window, only save the file")
args = parser.parse_args()

if not args.audio.exists():
    parser.error(f"file not found: {args.audio}")

# 1. Load the audio
# What does the original file look like (before librosa changes it)?
info = sf.info(args.audio)
print(f"File        : {args.audio}")
print(f"Original    : {info.samplerate} Hz, {info.channels} channel(s)")

# By default librosa.load:
#   - resamples to 22050 Hz (sr=22050)
#   - converts stereo to mono (mono=True) by averaging the two channels
y, sr = librosa.load(args.audio)

# 2. Basic info
duration = librosa.get_duration(y=y, sr=sr)
print(f"Sample rate : {sr} Hz")
print(f"Samples     : {len(y)}")
print(f"Duration    : {duration:.2f} sec")

# ---------------------------------------------------------------
# 3. FFT spectrum: which frequencies are in the whole recording, and how much
# ---------------------------------------------------------------
# The waveform lives in "time" (air pressure at each instant). The FFT
# (Fast Fourier Transform) turns the same signal into "frequency": it tells
# how much 100 Hz there is, how much 200 Hz, and so on.
#
# rfft = "real FFT". Audio samples are real numbers, so only half of the
# result is useful (0 Hz up to sr/2 = 11025 Hz). sr/2 is called the
# "Nyquist frequency": nothing above it can be captured at this sample rate.
#
# Hann window: fades both ends of the signal smoothly to 0. Without it, a
# signal that starts or stops abruptly shows fake frequencies in the FFT
# ("spectral leakage").
window = np.hanning(len(y))
spectrum = np.abs(np.fft.rfft(y * window))           # amplitude of each frequency
freqs = np.fft.rfftfreq(len(y), d=1 / sr)            # which frequency each bin is (Hz)
spectrum_db = 20 * np.log10(spectrum / spectrum.max() + 1e-10)  # in dB, max = 0 dB

# Loudest frequency above 80 Hz (so mains/AC hum is not picked up)
voice_band = freqs > 80
peak_freq = freqs[voice_band][np.argmax(spectrum[voice_band])]
print(f"FFT bins    : {len(freqs)}  (each bin = {freqs[1]:.3f} Hz)")
print(f"Peak freq   : {peak_freq:.0f} Hz  <- most energy is here")
# Note: this peak is not necessarily your pitch (F0)! A voice has harmonics
# at 2x, 3x, ... F0, and the 2nd harmonic is often louder than F0 itself
# (the shape of the throat and mouth boosts some frequencies).
# Use pitch.py (pYIN) to get the real pitch.

# 4. Mel spectrogram (this is what voice cloning models "see")
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
mel_db = librosa.power_to_db(mel, ref=np.max)
print(f"Mel shape   : {mel_db.shape}  (80 mel bands x time frames)")

# ---------------------------------------------------------------
# 5. Plot: waveform, FFT spectrum, Mel spectrogram
# ---------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9))

librosa.display.waveshow(y, sr=sr, ax=ax1)
ax1.set_title(f"Waveform ({args.audio.name})")

# FFT on a log x-axis, because the ear also hears frequency on a log scale
# (100 -> 200 Hz sounds like the same step as 1000 -> 2000 Hz).
ax2.plot(freqs[1:], spectrum_db[1:], linewidth=0.6)
ax2.axvline(peak_freq, color="red", linestyle="--", label=f"peak = {peak_freq:.0f} Hz")
ax2.set_xscale("log")
ax2.set_xlim(50, sr / 2)
ax2.set_ylim(-100, 5)
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Level (dB)")
ax2.set_title("FFT Spectrum (whole recording)")
ax2.legend(loc="upper right")

img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax3)
ax3.set_title("Mel Spectrogram")
fig.colorbar(img, ax=ax3, format="%+2.0f dB")

plt.tight_layout()
plt.savefig(args.out)
print(f"Plot saved  : {args.out}")
if not args.no_show:
    plt.show()
