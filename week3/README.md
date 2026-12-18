# Week 3 — Voice Cloning Studio and scoring

## Studio (`studio.py`, code in `voiceclone/app.py`)
A Gradio web app: upload or record a voice sample, type text, pick a language, and hear the text in that voice (XTTS-v2).

```bash
pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
python week3/studio.py            # then open http://127.0.0.1:7860
```
The first run downloads XTTS-v2 and asks you to accept its licence ([CPML](https://coqui.ai/cpml): non-commercial use only, including the generated audio).

What happens to a request:
1. **Checks before any model runs** (`voiceclone/audio_checks.py`):
   - The consent box must be ticked.
   - The text must be 1–400 characters, in one of the listed languages.
   - Uploads are limited to 20 MB, and at most 60 s of audio is decoded.
   - Unreadable files are refused with a clear message.
   - Silent or near-silent samples are refused, and at least 3 s of speech is required.
2. **Reference clean-up:** 16 kHz mono, optional noise reduction, silence trimmed, cut to 15 s, loudness set to −20 dBFS.
3. **Spoken consent (optional; required with `VOICECLONE_REQUIRE_SPOKEN_CONSENT=1`):** the speaker reads a random phrase with three code words. The recording passes only if all of the following hold:
   - it has speech;
   - it carries no studio watermark;
   - Whisper hears the phrase;
   - its voice matches the sample (ECAPA ≥ 0.43).

   The threshold sits between the lowest same-speaker score (0.470) and the highest different-speaker score (0.393) over 120 real CMU ARCTIC clips (`data/reports/scores_v3/consent_threshold.csv`).
4. **Cloning, within a time limit:** XTTS-v2 speaks the text sentence by sentence.
   - Text that would clearly take longer than the limit (120 s on CPU, 60 s on GPU) is refused up front.
   - Generation stops between sentences once the limit is reached.
   - A progress bar shows each sentence.
5. **Watermark:** an inaudible AudioSeal watermark plus WAV metadata saying the file is AI-generated.
6. **Comparison:** Mel-spectrograms of reference and clone with pitch on top, a pitch histogram, and the ECAPA similarity shown as a **low / medium / high** match.
   - Single clips vary a lot between runs: the same input once scored 0.47 and once 0.71. So the studio shows a band, not a precise percentage.

**Housekeeping.**
- Intermediate files are deleted after each request.
- Clones and Gradio's cache are deleted after an hour.
- The queue holds at most 8 requests, and one clone runs at a time.

On a CPU, cloning a 5 s sentence takes about 10 s. Noise reduction is off by default: on clean recordings it removes parts of the speech.

The same pipeline is served as an HTTP API (`voiceclone/api.py`): see the main README.

## Scoring (`score.py`, `compare.py`)
- **`score.py`:** scores every clip on:
  - **held-out speaker similarity** (primary): against the speaker's real recordings of other sentences;
  - **similarity to the reference** (secondary, inflated);
  - **similarity to the real recording** of the same sentence;
  - **Whisper `small.en` word error rate.**

  `--no-wer` skips transcription.
- **`compare.py`:** builds the results table (`figures/results_table.md` and `.csv`) with 95% bootstrap CIs, gap closed and pooled WER, plus the chart in `week2/README.md`.

```bash
python week3/score.py <eval_set_dir> <outputs_dir> <model_name> <out_csv> [--no-wer]
python week3/compare.py <scores_dir> figures
```
