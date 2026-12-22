# Voice Cloning Project: Notes

## What I built
A voice cloning pipeline using the pretrained XTTS-v2 model. It takes a short reference clip of a voice and some text, and generates speech in that voice. Steps: preprocess the reference clip, split the text into sentences, generate each sentence, and join the audio. A Streamlit app wraps the pipeline.

## Tools used
- Python, PyTorch, librosa, soundfile
- Coqui TTS (coqui-tts), model XTTS-v2 (pretrained, zero-shot cloning, no training)
- Streamlit for the app
- Git and GitHub (fork and branch workflow)
- CMU ARCTIC speakers slt (female) and bdl (male) for testing on other voices

## Licence note
XTTS-v2 is released under the Coqui Public Model License (non-commercial). This project is for educational use only. I only clone my own voice or voices I have permission to use.

## Preprocessing experiments (reference clip 27.5 s)
- Raw clip: good quality
- Resample + noise reduction + trim to 15 s + normalize: worse, voice sounded thinner
- Resample + trim to 15 s + normalize (no noise reduction): good
- Conclusion: noisereduce distorted the voice, so the final pipeline skips it.

## Multi-speaker test (CMU ARCTIC)
- Dataset: CMU ARCTIC speakers slt (female) and bdl (male). For each speaker I joined 5 short clips into a reference of about 15 s (scripts/05_make_arctic_ref.py).
- I cloned the same sentence ("Hello, this is a test sentence.") for slt, bdl and my own voice.
- slt sounded female and bdl sounded male, and each clone sounded like a different person.
- Listening comparison: the clones were very similar to their reference voices.
- My own voice: the clone captured my general tone, with small differences from the original.
- Conclusion: zero-shot cloning with XTTS-v2 from one short clip works well. Clean, steady reference clips of about 15 s gave the closest results.

## What broke and how I fixed it
- Import error about torchcodec: installed the codec extra (coqui-tts[codec]).
- Missing module "six": installed it with pip.
- Crash "NoneType has no attribute get_seq_length": transformers version 5 was incompatible with XTTS. Fixed by pinning transformers>=4.57,<5.
- Noise reduction made the cloned voice worse: switched it off by default.
- First ARCTIC download was only 196 bytes (wrong file name, not an archive): used the correct file names with curl -L.
- Pushed with a missing file in the git add command, so nothing was committed: created the file and committed again.
- Pasted terminal output back into the terminal by mistake: only paste commands, and create files in the editor.

## What I learned
- Zero-shot cloning needs no training, but the reference clip quality matters a lot.
- More processing is not always better. Listening tests showed noise reduction hurt the result.
- Library version mismatches are common. Pinning versions in requirements.txt makes the project reproducible.
- The fork, branch and pull request workflow: always check the base branch before creating a PR.

## Limitations
- Generation is slow on CPU (about 1-2 minutes per sentence).
- The model is about 2 GB, so free hosting is difficult. The demo runs locally.
- Very long or unusual text (numbers, abbreviations) may be read incorrectly.