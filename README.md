# Voice-Cloning_TL

Repo for my voice cloning project. The aim is to take a short reference clip of a speaker and generate new speech in that voice, while learning how the underlying audio processing and synthesis pipeline actually works.

## How I'm approaching it

I'm building this bottom-up so I understand each stage before adding the next:

- Start at the raw audio level: load `.wav` files, look at sampling rates, waveforms, and Mel-spectrograms, and test how noise cleanup changes the signal.
- Move to zero-shot synthesis: run an open-source voice cloning model on GPU, see how speaker embeddings condition the output, and test where quality breaks down on short or noisy recordings.
- Build a small interface on top to upload or record a sample, synthesize speech, and compare the original and cloned audio side by side.
- Add basic responsible-use safeguards (consent prompt and output watermarking) once the core pipeline works.


## Local setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
