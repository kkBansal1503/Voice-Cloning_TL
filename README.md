# Voice-Cloning_TL

An end-to-end **XTTS-v2** voice cloning studio, fine-tuning pipeline, and evaluation toolkit built with **Coqui TTS**, **Streamlit**, and **PyTorch**.

Run the interactive studio (`app.py`) to synthesize speech in a reference voice using either the **Base XTTS-v2** model or the **8-epoch fine-tuned XTTS-v2** checkpoint, apply optional background noise reduction, and inspect a **side-by-side Mel-spectrogram comparison**. Companion scripts provide quantitative speaker-similarity & WER evaluation (`evaluate.py`) and single-clip acoustic analysis (`audio_analyzer.py`).

---

## Features

- **Interactive Streamlit Studio (`app.py`)**
  - Switch between **Base XTTS-v2** (`tts_models/multilingual/multi-dataset/xtts_v2`) and a local **Fine-Tuned XTTS-v2 (8-epoch)** checkpoint (`best_model.pth` + `config.json`).
  - Automatic compute device selection (`cuda` when available, otherwise `cpu`).
  - Multilingual synthesis across 7 languages: English (`en`), Hindi (`hi`), Spanish (`es`), French (`fr`), German (`de`), Italian (`it`), and Portuguese (`pt`).
  - Reference voice input via **WAV upload** or **live microphone recording**.
  - Optional background noise reduction using `noisereduce` (stationary spectral gating, adjustable strength `0.3`–`1.0`, default `0.8`).
  - Inline audio playback, **side-by-side Mel-spectrogram comparison** (Reference Voice vs. Generated Audio, 128 mel bands, `magma` colormap), and one-click WAV download.
  - Built-in **Responsible AI consent gate** that disables generation until the user confirms permission and AI-disclosure commitment.
- **Quantitative Model Evaluation (`evaluate.py`)**
  - Compares **Base XTTS-v2** and **Fine-Tuned XTTS-v2** outputs against a reference WAV and target prompt text.
  - Computes **Speaker Similarity** (cosine similarity of `Resemblyzer` voice embeddings, higher is better) and **Word Error Rate (WER)** via `faster-whisper` (`base.en`, `int8`) + `jiwer` (lower is better).
- **Acoustic Signal Analysis (`audio_analyzer.py`)**
  - Inspects a single WAV file and prints sample rate, duration, sample count, channel count, and peak amplitude (with digital-silence detection).
  - Generates a 3-panel plot saved to `audio_analysis.png` (300 DPI): **Waveform**, **Hanning-windowed FFT Frequency Spectrum (dB)**, and **128-band Mel Spectrogram**.
- **Fine-Tuning Pipeline (`notebooks/xtts_ljspeech_finetune.ipynb`)**
  - Google Colab (T4 GPU) notebook for downloading **LJSpeech-1.1**, slicing training subsets, fine-tuning **XTTS-v2** with `GPTTrainer`, and tracking TensorBoard evaluation loss.

---

## Workflow Overview

```mermaid
flowchart LR
    A["LJSpeech-1.1 Dataset"] --> B["Colab Fine-Tuning<br/>(xtts_ljspeech_finetune.ipynb)"]
    B --> C["Local Checkpoint<br/>(best_model.pth + config.json)"]
    D["Reference Voice<br/>(Upload / Mic)"] --> E["Noise Reduction<br/>(noisereduce, optional)"]
    E --> F["Streamlit Studio<br/>(app.py)"]
    C --> F
    G["Base XTTS-v2"] --> F
    F --> H["Generated WAVs &<br/>Mel-Spectrogram Comparison"]
    H --> I["evaluate.py<br/>(Speaker Sim + WER)"]
    H --> J["audio_analyzer.py<br/>(Waveform / FFT / Mel PNG)"]
```

---

## Repository Structure

```text
Voice-Cloning_TL/
├── app.py                                       # Streamlit Voice Cloning Studio UI
├── evaluate.py                                  # Speaker similarity (Resemblyzer) & WER (Whisper) CLI
├── audio_analyzer.py                            # Single-file waveform, FFT, and Mel-spectrogram plotter
├── notebooks/
│   └── xtts_ljspeech_finetune.ipynb             # Google Colab XTTS-v2 fine-tuning notebook
├── experiments/
│   └── xtts-v2-ljspeech-300-20ep/
│       ├── README.md                            # 8-epoch vs. 20-epoch experiment report & decision
│       └── metrics.csv                          # Recorded evaluation metrics for both runs
├── Contribute.md                                # Fork-and-branch contribution workflow
├── requirements.txt                             # Python dependencies for studio, analysis, and eval
├── .gitignore                                   # Excludes datasets, audio files, checkpoints, and envs
└── README.md
```

> **Note:** Large datasets (`archive/`, `LJSpeech-1.1/`), audio files (`*.wav`, `*.mp3`), and model checkpoints (`*.pth`, `*.safetensors`, `checkpoints_v2/`, `outputs_v2/`, `run/`) are intentionally excluded via `.gitignore`.

---

## Installation

Create a Python virtual environment and install the dependencies from `requirements.txt`:

```bash
python -m venv .venv
# Linux / macOS / WSL
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Fine-Tuning Notebook:** `notebooks/xtts_ljspeech_finetune.ipynb` runs on Google Colab and additionally uses `coqui-tts-trainer` and `tensorboard` (listed as commented optional entries in `requirements.txt`).

---

## Local Model Setup (Fine-Tuned Checkpoint)

`Base XTTS-v2` downloads automatically on first use via Coqui TTS. To use the **Fine-Tuned Model** option in `app.py`, place your checkpoint files locally (`best_model.pth` and `config.json`) — recommended: the **8-epoch** checkpoint (`kaineuralis/tts-ljspeech-ft-8ep`; see [Experiment Results](#experimental-results-8-epochs-vs-20-epochs) below).

`app.py` currently points to these WSL-style paths:

```python
CKPT_PATH = "/mnt/c/Users/hssch/Downloads/xtts_ckpt/best_model.pth"
CFG_PATH = "/mnt/c/Users/hssch/Downloads/xtts_ckpt/config.json"
```

If you store the checkpoint elsewhere (or are running natively on Windows/macOS/Linux), update `CKPT_PATH` and `CFG_PATH` in `app.py` before launching.

---

## Usage

### 1. Launch the Voice Cloning Studio (`app.py`)

```bash
streamlit run app.py
```

1. Choose **Compute Device** (`cuda` or `cpu`) in the sidebar.
2. Enter the text to synthesize and choose a language.
3. Select **Base XTTS-v2** or **Fine-Tuned Model**.
4. Provide a reference voice by uploading a `.wav` file or recording from your microphone.
5. *(Optional)* Keep **Clean background noise (noisereduce)** enabled and adjust the reduction strength slider (`0.3`–`1.0`; saves cleaned audio to `reference_cleaned.wav`).
6. Read the Responsible AI notice and check the consent confirmation box.
7. Click **Generate Cloned Audio** to produce `out_base.wav` or `out_finetuned.wav`, play it back inline, inspect the **side-by-side Mel-spectrogram comparison**, and download the generated WAV (`xtts_base_clone.wav` or `xtts_finetuned_clone.wav`).

To compare both models visually, run generation once with **Base XTTS-v2** and once with **Fine-Tuned Model** using the same reference clip and prompt text. Both output WAVs (`out_base.wav` and `out_finetuned.wav`) are saved in the working directory for downstream evaluation.

### 2. Evaluate Both Models Against Reference (`evaluate.py`)

```bash
python evaluate.py
```

The script interactively prompts for:
- Reference WAV path
- Base XTTS-v2 WAV path (e.g., `out_base.wav`)
- Fine-Tuned XTTS-v2 WAV path (e.g., `out_finetuned.wav`)
- Target prompt text

It loads `VoiceEncoder` (CPU) and `WhisperModel("base.en", device="cpu", compute_type="int8")`, decodes audio at 16 kHz mono via `librosa`, and prints **Duration**, **Peak Amplitude**, **Speaker Similarity**, **WER**, and the **ASR Transcript** for both models.

### 3. Inspect a Single Audio File (`audio_analyzer.py`)

Edit `audio_path` at line 7 of `audio_analyzer.py` to point to the WAV file you want to inspect (defaults to `out_base.wav`), then run:

```bash
python audio_analyzer.py
```

It prints audio metadata to the terminal and writes a 3-panel visualization (Waveform, FFT Frequency Spectrum up to `min(5000, sr/2)` Hz, and 128-band Mel Spectrogram) to `audio_analysis.png`.

### 4. Fine-Tuning Notebook (`notebooks/xtts_ljspeech_finetune.ipynb`)

Designed for **Google Colab (T4 GPU)** with Google Drive storage:

1. Downloads and extracts **LJSpeech-1.1** (`13,100` clips, 22,050 Hz mono PCM WAV) to `/content/drive/MyDrive/datasets`.
2. Creates a 300-clip subset (`ljspeech_300`) and a 150-clip subset (`/content/ljspeech_150`) used in the training cell.
3. Downloads base XTTS-v2 files (`dvae.pth`, `mel_stats.pth`, `vocab.json`, `model.pth`).
4. Fine-tunes `GPTTrainer` (`518,442,047` parameters) with the following configuration:
   - `BATCH_SIZE = 1`, `GRAD_ACUMM_STEPS = 32`, `EPOCHS = 8`, `LR = 5e-6`
   - Optimizer: `AdamW` (`betas=[0.9, 0.96]`, `eps=1e-8`, `weight_decay=1e-2`), `MultiStepLR` scheduler
   - Audio config: `sample_rate=22050`, `dvae_sample_rate=22050`, `output_sample_rate=24000`
   - Conditioning / length limits: `min_conditioning_length=66150` (~3s), `max_conditioning_length=132300` (~6s), `max_wav_length=255995` (~11.6s), `max_text_length=200`
   - Validation split: `eval_split_size=0.1` (`eval_split_max_size=32`), checkpoints every `200` steps (`save_n_checkpoints=2`), logged to TensorBoard
5. In the saved 8-epoch Colab run log, validation `avg_loss` decreased steadily every epoch from `3.6601` (epoch 0) down to `3.0260` (epoch 7, `best_model_945.pth`). *(Note: running-average `loss_mel_ce` printed `nan` during epochs 2–3 in the notebook log, while per-step and evaluation losses remained finite and improved monotonically.)*

---

## Experimental Results: 8 Epochs vs. 20 Epochs

A separate **20-epoch** fine-tuning run was trained on the 300-clip LJSpeech subset (`kaineuralis/tts-ljspeech-ft-300`) and evaluated against the earlier **8-epoch** checkpoint (`kaineuralis/tts-ljspeech-ft-8ep`) and **Base XTTS-v2**. Full details are recorded in [`experiments/xtts-v2-ljspeech-300-20ep/README.md`](experiments/xtts-v2-ljspeech-300-20ep/README.md) and [`metrics.csv`](experiments/xtts-v2-ljspeech-300-20ep/metrics.csv).

| Run | Model | Epochs | Duration | Peak | Speaker Similarity (↑) | WER (↓) | ASR Transcript |
|---|---|---:|---:|---:|---:|---:|---|
| 8-epoch eval | Base XTTS-v2 | 0 | 7.69s | 1.000 | 0.7302 | 0.0000 (0.0%) | `Hello, this is a voice cloning test generated directly from our studio app.` |
| 8-epoch eval | Fine-Tuned XTTS-v2 (`tts-ljspeech-ft-8ep`) | 8 | 6.31s | 1.000 | **0.7460** | 0.0000 (0.0%) | `Hello. This is a voice cloning test, generated directly from our studio app.` |
| 20-epoch eval | Base XTTS-v2 | 0 | 8.95s | 1.000 | 0.7597 | 0.0769 (7.7%) | `This is a voice cloning test, generated directly from our studio app.` |
| 20-epoch eval | Fine-Tuned XTTS-v2 (`tts-ljspeech-ft-300`) | 20 | 8.67s | 1.000 | 0.6768 | 0.0000 (0.0%) | `Hello, this is a voice cloning test generated directly from our studio app.` |

### Why the 8-Epoch Model Is Used

- **8 epochs improved speaker similarity:** **+0.0158** over its Base XTTS-v2 run (`0.7302` → `0.7460`) while maintaining **0.0% WER**.
- **20 epochs regressed on speaker similarity:** **-0.0829** compared to its Base XTTS-v2 run (`0.7597` → `0.6768`) and **-0.0692** relative to the 8-epoch checkpoint (`0.7460` → `0.6768`).
- Although both fine-tuned models achieved **0.0% WER** (the 20-epoch baseline dropped `"Hello,"` for 7.7% WER), the **8-epoch checkpoint** is retained as the default fine-tuned model in the studio because it preserves and improves speaker similarity without overfitting to the single-speaker LJSpeech voice.

---

## Responsible AI & Consent

Voice cloning carries misuse risks. As enforced in `app.py`:
- Only clone voices you **own** or have **explicit permission** to use.
- Clearly disclose all synthesized audio as **AI-generated**.

---

## Contributing

This repository uses a fork-and-personal-branch workflow. See [`Contribute.md`](Contribute.md) for step-by-step instructions.

---

## Attribution

- **Base Model:** [Coqui XTTS-v2](https://github.com/idiap/coqui-ai-TTS) (`tts_models/multilingual/multi-dataset/xtts_v2`)
- **Dataset:** [The LJ Speech Dataset (v1.1)](https://keithito.com/LJ-Speech-Dataset/) — public domain recordings by Linda Johnson, aligned and annotated by Keith Ito (2017).
