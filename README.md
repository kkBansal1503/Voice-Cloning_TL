# Voice Cloning and Speech Synthesis

Clone a voice from a 5–10 second clip and make it speak your own text, using **XTTS-v2** and a **Gradio** web app.

## Features

- Upload or record a voice sample
- Noise cleaning with `noisereduce`
- Speech in English or Hindi
- Original vs. cloned Mel-spectrograms side by side
- Consent checkbox, plus a beep and metadata watermark on the output

## How it works

Voice clip → noise cleaning → XTTS-v2 (makes speaker embedding, adds your text) → watermark → cloned speech

## Run the web studio (Google Colab)

1. Open `voice_cloning.ipynb` in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells.
4. Open the `gradio.live` link.
5. Add a voice clip, type text, pick the language, tick consent and click **Clone**.

## Run the audio analyzer (local)

Compares two voices using their waveforms, FFTs and Mel-spectrograms.

![Female (Voice 1) vs male (Voice 2)](results/analyzer_result.png)

Voice 1 (female) has a higher base pitch than Voice 2 (male).

Download  the project folder and then paste this code to the terminal.
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

pip install librosa matplotlib numpy
python analyzer.py
```

## Project structure

| Path | Contents |
|---|---|
| `analyzer.py` | Audio analysis plots |
| `voice_cloning.ipynb` | Cloning model and web app |
| `sample/` | Input voices |
| `results/` | Cloned voices and graphs |

## Results

![Voice 1 graph](results/voice1_clone_graph.png)
Voice 1 (female) cloned output

![Voice 2 graph](results/voice2_clone_graph.png)
Voice 2 (male) cloned output

## Experiment: clip length and noise cleaning

Average cosine similarity (2 voices, 3 runs each):

| Clip | Cleaning off | Cleaning on |
|---|---|---|
| 5 s | 0.607 | 0.473 |
| 10 s | 0.642 | 0.482 |
| 20 s | 0.654 | 0.476 |

**Finding:** noise cleaning lowered similarity in every case. Longer clips gave a small improvement, mostly by 10 s.

**Limitations:** only two speakers, and XTTS was used both to clone and to score.

## Demo



## Responsible use

Clone only your own voice, or a voice you have permission to use. Do not use this to impersonate or mislead anyone. XTTS-v2 is licensed for non-commercial use.

## Credits

- Sample voices (`sample/`) are generated with [TTSMaker](https://ttsmaker.com)
- Voice cloning: XTTS-v2 by Coqui, via the `coqui-tts` library