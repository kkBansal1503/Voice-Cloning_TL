# Week 2: Zero-shot voice cloning

Name: Ganesh Kumar
Enrollment No: 24322016

`voice_cloning_xtts.ipynb` takes one short recording of my voice and speaks any text in that voice,
using **XTTS-v2** on a free Google Colab GPU. An optional last section compares it with **Chatterbox**.

## How to run

1. Open [colab.research.google.com](https://colab.research.google.com), choose **Upload**, and select
   `voice_cloning_xtts.ipynb`.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells from top to bottom (Shift + Enter). Three cells need you:
   - **Section 3:** tick the consent box.
   - **Section 4:** upload `my_voice_clean.wav` from Week 1 (6 to 30 seconds of clear speech).
   - **Section 5:** read the model licence, then type `y` and press Enter if you agree.
4. Change `TEXT` in section 7 and run that cell again to say something else.
5. Section 10 downloads all results as a zip file.

## Output files

| File | What it is |
|------|------------|
| `reference.wav` | The recording the model listened to |
| `clone_en.wav`, `clone_hi.wav` | The cloned voice in English and Hindi |
| `temperature_*.wav` | The same sentence at three temperatures |
| `reference_vs_clone.png` | Mel spectrograms of the real voice and the clone |
| `similarity.png` | Similarity of the clone to my voice, next to other people's voices |
| `chatterbox_en.wav` | Chatterbox's version (only if section 11 is run; not in the zip, download it from the Files panel) |

## What to learn this week

- **Zero-shot cloning**: the model is not trained on my voice. It hears a few seconds of it at run time
  and imitates it. *Fine-tuning* is the opposite: training the model further on many recordings.
- **Speaker embedding**: 512 numbers that describe who is speaking. The same person gives similar
  numbers, different people give different ones.
- **Conditioning latents**: a second description of the reference that carries style and rhythm.
- **Tokens**: the model works with numbers, so text is cut into small pieces, each with its own number.
  Audio is turned into tokens too.
- **GPT (autoregressive model)**: predicts the next audio token from all earlier ones, one at a time.
  This is why each run can sound a little different.
- **Vocoder (HiFi-GAN)**: turns the model's internal representation into a waveform we can hear.
- **Temperature**: how much randomness is allowed when picking the next token.
- **Cosine similarity**: how closely two embeddings point in the same direction (1 = same).

## XTTS-v2 and Chatterbox

|  | XTTS-v2 | Chatterbox |
|--|---------|------------|
| Languages | 17, including Hindi | English model, plus a multilingual model with 23 including Hindi |
| Licence | Coqui Public Model License, non-commercial only | MIT |
| Watermark | None | Inaudible watermark built in |

## My results

Reference: 13.7 seconds of my voice from Week 1. Model: XTTS-v2 on Colab.

|  | Reference | English clone | Hindi clone |
|--|-----------|---------------|-------------|
| Duration (sec) | 13.7 | 5.7 | 3.9 |
| Median pitch (Hz) | 131 | 126 | 135 |
| Spectral centroid (Hz) | 1107 | 1550 | 1106 |
| Voiced frames (%) | 67 | 29 | 48 |

**Speaker similarity** (cosine, English clone):

| Compared with my real voice | Score |
|-----------------------------|-------|
| My clone | 0.64 |
| 58 other voices, average | about 0.15 (read from the plot) |
| 58 other voices, closest one | about 0.35 (read from the plot) |

![Similarity](results/similarity.png)

**Temperature** (same sentence, same seed):

| Temperature | Median pitch (Hz) | Voiced frames (%) |
|-------------|-------------------|-------------------|
| 0.3 | 130 | 41 |
| 0.75 | 126 | 29 |
| 1.0 | 120 | 6 |

What this shows:
- The clone is much closer to my voice than any of the 58 other voices, and its pitch is within 5 Hz of mine.
- It is not a perfect copy. The English clone is brighter (higher centroid). Different words and a
  different language can also move this number, so it is not only a cloning error.
- pYIN found a clear pitch in fewer frames of the clone, and fewer still at higher temperature. This may mean
  a rougher or breathier voice. It also means the clone's pitch numbers rest on few frames, above
  all at temperature 1.0.
- This is one run with one seed, so the temperature pattern is a first hint, not a rule.

By ear (fill in after listening):
- Best temperature, and why:
- What sounds wrong in the clone:

## Consent and privacy

- Clone only your own voice, or the voice of someone who has clearly agreed.
- Tell listeners that the audio is synthetic.
- The notebook stores audio inside its outputs. Use **Edit > Clear all outputs** before
  pushing it to GitHub. Do not push `.wav` files (the `.gitignore` files block them).

## If something goes wrong

| Problem | Fix |
|---------|-----|
| "No GPU found" | Runtime > Change runtime type > T4 GPU, then start again from the top |
| `CUDA out of memory` | Runtime > Restart session, then run from the top |
| Clone sounds noisy or echoing | Record the reference again in a quiet room, close to the mic |
| Words skipped or repeated | Try another `seed`, a lower `temperature`, or shorter sentences |
| Hindi sounds wrong | Write the text in Devanagari, not in Roman letters |
