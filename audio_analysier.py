import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

def analyze_audio(audio_path):
    # Load audio after checking whether the file exists
    if not os.path.exists(audio_path):
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )
    audio, sr = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )
    # Calculate audio duration and display basic information
    duration = len(audio) / sr
    audio_info = (
        f"Sampling Rate: {sr} Hz\n"
        f"Total Samples: {len(audio)}\n"
        f"Duration: {duration:.2f} seconds"
    )
    # Create output directory if it doesn't exist
    os.makedirs("outputs", exist_ok=True)

    # 1. WAVEFORM ANALYSIS
    # Generate time values for each audio sample
    time = np.arange(len(audio)) / sr
    # Plot audio amplitude against time
    plt.figure(figsize=(14, 4))
    plt.plot(time, audio)
    plt.title("Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.tight_layout()
    # Save waveform plot
    waveform_path = "outputs/waveform.png"
    plt.savefig(waveform_path)
    plt.close()

    # 2. FFT FREQUENCY ANALYSIS
    # Remove the mean amplitude to eliminate the DC component
    audio_clean = audio - np.mean(audio)
    # Convert audio from time domain to frequency domain
    fft_values = np.fft.rfft(audio_clean)
    # Calculate the magnitude of each frequency component
    fft_magnitude = np.abs(fft_values)
    # Generate frequency values corresponding to FFT results
    frequencies = np.fft.rfftfreq(
        len(audio_clean),
        d=1 / sr
    )
    # Plot frequency against its magnitude
    plt.figure(figsize=(14, 4))
    plt.plot(frequencies, fft_magnitude)
    plt.title("FFT Frequency Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid()
    plt.tight_layout()
    # Save FFT plot
    fft_path = "outputs/fft_spectrum.png"
    plt.savefig(fft_path)
    plt.close()

    # 3. STFT SPECTROGRAM
    # Apply STFT to analyze frequencies across short audio frames
    stft = librosa.stft(
        audio,
        n_fft=2048,
        hop_length=512
    )
    # Extract magnitude from the complex STFT values
    stft_magnitude = np.abs(stft)
    # Convert STFT magnitudes into decibel values
    stft_db = librosa.amplitude_to_db(
        stft_magnitude,
        ref=np.max
    )
    # Display the STFT spectrogram
    plt.figure(figsize=(14, 5))
    librosa.display.specshow(
        stft_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="hz"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title("STFT Spectrogram")
    plt.tight_layout()
    # Save STFT spectrogram
    stft_path = "outputs/stft_spectrogram.png"
    plt.savefig(stft_path)
    plt.close()

    # 4. MEL-SPECTROGRAM
    # Generate Mel-Spectrogram using the Mel frequency scale
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
        power=2.0
    )
    # Convert Mel-Spectrogram power values into decibels
    mel_db = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max
    )
    # Display the Mel-Spectrogram
    plt.figure(figsize=(14, 5))
    librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="mel"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel-Spectrogram")
    plt.tight_layout()
    # Save Mel-Spectrogram
    mel_path = "outputs/mel_spectrogram.png"
    plt.savefig(mel_path)
    plt.close()

    print("Audio analysis completed successfully!")

    # Return audio information and paths of all generated plots
    return (
        audio_info,
        waveform_path,
        fft_path,
        stft_path,
        mel_path
    )

# Run analysis only when this file is executed directly
if __name__ == "__main__":
    analyze_audio("Audio_Samples/my_voice.wav")