# Voice-Cloning_TL# Voice Cloning & Speech Synthesis

Zero-shot voice cloning with the pretrained XTTS-v2 model. Give it a short reference clip and some text, and it generates speech in that voice. This is a Tinkering Lab Winter Project 2026 submission.

![App screenshot](docs/app_screenshot.png)

## How it works
1. Preprocess the reference clip: resample to 22050 Hz, trim silence, cap at 15 s, normalize volume. Noise reduction is off because listening tests showed it made the clone worse.
2. Split the text into sentences.
3. Generate each sentence with XTTS-v2 using the reference clip.
4. Join the audio with short pauses and save it.

## Project structure
- `scripts/01_plot_audio.py`: plot a waveform and mel-spectrogram
- `scripts/02_first_tts.py`: first XTTS-v2 test
- `scripts/03_preprocess.py`: reference clip preprocessing
- `scripts/04_pipeline.py`: full pipeline with long-text handling
- `scripts/05_make_arctic_ref.py`: builds reference clips from CMU ARCTIC speakers
- `app.py`: Streamlit app
- `notes.md`: experiments, what broke and what I learned

## Install
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads the XTTS-v2 model (about 2 GB) and asks you to accept the Coqui non-commercial licence (CPML).

## Run
Command line:
```
python scripts/04_pipeline.py samples/my_voice.wav "Hello, this is a test." outputs/result.wav
```
App:
```
streamlit run app.py
```
Put your reference clip (a clean 10-15 s WAV) at `samples/my_voice.wav`. Audio files are not included in this repo.

## Tools
Python, PyTorch, librosa, soundfile, Coqui TTS (XTTS-v2), Streamlit.

## Data
No training data was used. XTTS-v2 is pretrained. For testing on other voices I used two speakers (slt, female, and bdl, male) from the CMU ARCTIC database (http://festvox.org/cmu_arctic/) and my own voice.

## Results
The clones of the ARCTIC speakers were very similar to their references. My own voice matched less closely, probably because my recordings were compressed phone audio. See `notes.md`.

## Limitations
- Slow on CPU (about 1-2 minutes per sentence)
- The model is about 2 GB, so free hosting is difficult
- Reference quality strongly affects the result

## Licence and ethics
XTTS-v2 uses the Coqui Public Model License (non-commercial). This project is for educational use only. Only clone your own voice or a voice you have permission to use.