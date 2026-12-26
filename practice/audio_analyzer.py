
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


# -----------------------------------------
# LOAD AUDIO
# -----------------------------------------

def load_audio(audio_path):

    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    y, sr = librosa.load(audio_path, sr=None, mono=True)

    if len(y) == 0:
        raise ValueError("Audio file is empty.")

    duration = len(y) / sr

    print("Audio loaded successfully!")
    print("Sample Rate:", sr)
    print("Duration:", round(duration, 2), "seconds")
    print("Total Samples:", len(y))

    return y, sr


# -----------------------------------------
# AMPLITUDE ENVELOPE
# -----------------------------------------

def amplitude_envelope(signal, frame_size, hop_length):

    envelope = []

    for i in range(0, len(signal), hop_length):

        frame = signal[i:i + frame_size]

        if len(frame) > 0:
            envelope.append(np.max(np.abs(frame)))

    return np.array(envelope)


# -----------------------------------------
# RMS ENERGY
# -----------------------------------------

def rms_energy(signal, frame_size, hop_length):

    return librosa.feature.rms(
        y=signal,
        frame_length=frame_size,
        hop_length=hop_length
    )[0]


# -----------------------------------------
# ZERO CROSSING RATE
# -----------------------------------------

def zero_crossing_rate(signal, frame_size, hop_length):

    return librosa.feature.zero_crossing_rate(
        y=signal,
        frame_length=frame_size,
        hop_length=hop_length
    )[0]


# -----------------------------------------
# WAVEFORM
# -----------------------------------------

def plot_waveform(signal, sr):

    plt.figure(figsize=(15, 5))

    librosa.display.waveshow(signal, sr=sr, alpha=0.5)

    plt.title("Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.show()


# -----------------------------------------
# AMPLITUDE ENVELOPE PLOT
# -----------------------------------------

def plot_amplitude_envelope(signal, sr, frame_size, hop_length):

    envelope = amplitude_envelope(signal, frame_size, hop_length)

    times = librosa.frames_to_time(
        np.arange(len(envelope)),
        sr=sr,
        hop_length=hop_length
    )

    plt.figure(figsize=(15, 5))

    librosa.display.waveshow(signal, sr=sr, alpha=0.4)
    plt.plot(times, envelope, color="red")

    plt.title("Amplitude Envelope")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.show()


# -----------------------------------------
# RMS PLOT
# -----------------------------------------

def plot_rms(signal, sr, frame_size, hop_length):

    rms = rms_energy(signal, frame_size, hop_length)

    times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sr,
        hop_length=hop_length
    )

    plt.figure(figsize=(15, 5))

    librosa.display.waveshow(signal, sr=sr, alpha=0.4)
    plt.plot(times, rms, color="red")

    plt.title("RMS Energy")
    plt.xlabel("Time (seconds)")
    plt.ylabel("RMS Energy")

    plt.tight_layout()
    plt.show()


# -----------------------------------------
# ZCR PLOT
# -----------------------------------------

def plot_zcr(signal, sr, frame_size, hop_length):

    zcr = zero_crossing_rate(signal, frame_size, hop_length)

    times = librosa.frames_to_time(
        np.arange(len(zcr)),
        sr=sr,
        hop_length=hop_length
    )

    plt.figure(figsize=(15, 5))

    plt.plot(times, zcr, color="red")

    plt.title("Zero Crossing Rate")
    plt.xlabel("Time (seconds)")
    plt.ylabel("ZCR")

    plt.tight_layout()
    plt.show()


# -----------------------------------------
# STFT AND POWER SPECTROGRAM
# -----------------------------------------

def plot_spectrogram(signal, sr, n_fft, hop_length):

    stft = librosa.stft(
        signal,
        n_fft=n_fft,
        hop_length=hop_length
    )

    power_spec = np.abs(stft) ** 2

    log_spec = librosa.power_to_db(
        power_spec,
        ref=np.max
    )

    plt.figure(figsize=(15, 6))

    librosa.display.specshow(
        power_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="linear"
    )

    plt.colorbar(format="%+2.0f")
    plt.title("Power Spectrogram")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(15, 6))

    librosa.display.specshow(
        log_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="log"
    )

    plt.colorbar(format="%+2.0f")
    plt.title("Log Frequency Spectrogram")
    plt.tight_layout()
    plt.show()


# -----------------------------------------
# MEL SPECTROGRAM
# -----------------------------------------

def plot_mel_spectrogram(signal, sr, n_fft, hop_length):

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=128
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    plt.figure(figsize=(15, 6))

    librosa.display.specshow(
        log_mel,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop_length
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")

    plt.tight_layout()
    plt.show()


# -----------------------------------------
# MAIN AUDIO ANALYZER
# -----------------------------------------

def analyze_audio(audio_path):

    y, sr = load_audio(audio_path)

    frame_size = 1024
    hop_length = 512
    n_fft = 2048

    print("\nGenerating Audio Analysis...\n")

    plot_waveform(y, sr)

    plot_amplitude_envelope(
        y, sr, frame_size, hop_length
    )

    plot_rms(
        y, sr, frame_size, hop_length
    )

    plot_zcr(
        y, sr, frame_size, hop_length
    )

    plot_spectrogram(
        y, sr, n_fft, hop_length
    )

    plot_mel_spectrogram(
        y, sr, n_fft, hop_length
    )

    print("\nAudio Analysis Completed!")


# -----------------------------------------
# RUN SCRIPT
# -----------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Audio Analyzer using Librosa"
    )

    parser.add_argument(
        "audio_path",
        help="Path to the input audio file"
    )

    args = parser.parse_args()

    analyze_audio(args.audio_path)
