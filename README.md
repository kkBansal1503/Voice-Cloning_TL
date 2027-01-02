# Voice-Cloning_TL

# Voice Cloning & Speech Synthesis Studio

A web app that takes a 5–10 second voice sample and reads any English text in a similar voice. It uses the XTTS-v2 model and shows the original and cloned audio as spectrograms.

# How it works
The user uploads or records a short voice sample.
Background noise is reduced with noisereduce.
XTTS-v2 takes the speaker's characteristics from the sample (a speaker embedding).
The model speaks the typed text in that voice.
A beep and an "AI-generated" tag are added to the output.
The app plays the result and shows both Mel-spectrograms.

# Project files
# File	                                       # Purpose
audio_analyzer.py	                            Plots the waveform and Mel-spectrogram of an audio file
voice_cloning.ipynb                         	Colab notebook that clones a voice
app.py                                      	Gradio web studio
requirements.txt                             	Libraries for the audio analyzer
.gitignore	                                    Keeps audio files and the virtual environment out of Git
samples/                                    	Example input, cloned output and spectrogram

# Weekly work

# Week 1: Sound waves, FFT and spectrograms

Sampling rate is the number of audio samples per second, measured in Hz.
Waveform shows how the signal's amplitude changes over time.
FFT splits a signal into the frequencies it contains.
Mel-spectrogram shows those frequencies over time, on a scale closer to human hearing.

Built audio_analyzer.py with librosa and matplotlib. It prints the sampling rate and duration, plots both graphs and saves them as spectrogram.png. It was run on clips from the CMU ARCTIC database.

# Week 2: Voice cloning

Built voice_cloning.ipynb on Google Colab with a GPU, using XTTS-v2 through the coqui-tts package. XTTS-v2 is a zero-shot model: it can imitate a new voice from a short sample without being trained on it.

# Week 3: Web studio

Built app.py with Gradio. Users can upload or record a sample, type text, play the cloned speech and compare the two spectrograms. Noise reduction is applied to the input, and a consent box must be ticked before cloning.

# Week 4: Ethics, polish and demo

Added a short beep at the start and end of each output, an "AI-generated" comment in the WAV file, this README and a demo video.

# Web studio (Google Colab)

1.Open a new notebook and select a T4 GPU under Runtime → Change runtime type.
2.Run each block in its own cell:
   1.!pip install "coqui-tts[codec]" gradio noisereduce
   2.from google.colab import files
     files.upload()   # choose app.py
   3.!python app.py
3.Open the gradio.live link. Keep the cell running while you use the app.

# Limitations

The app generates English only.
Quality depends on the sample. Background noise or very short clips reduce the similarity.
A GPU is recommended, as generation on a CPU is much slower.
The public link is temporary.

# References

Librosa documentation
coqui-tts package
Gradio quickstart
CMU ARCTIC speech database
