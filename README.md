<p align="center">
  <img src="assets/readme/banner.png" alt="Resonance: voice cloning studio" width="100%">
</p>

<p align="center">
  <b>Give it ten seconds of a voice and any sentence. It speaks that sentence in that voice.</b><br>
  A voice-cloning and speech-synthesis studio that runs on your own machine.
</p>

<p align="center">
  <a href="https://github.com/gautamhardik/Resonance/actions/workflows/tests.yml"><img src="https://github.com/gautamhardik/Resonance/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.10 to 3.12">
  <img src="https://img.shields.io/badge/model-Chatterbox-c8ff4d?labelColor=111" alt="Chatterbox">
  <img src="https://img.shields.io/badge/watermark-AudioSeal-e6e6e2?labelColor=111" alt="AudioSeal">
  <img src="https://img.shields.io/badge/3D-Three.js-white?logo=threedotjs&logoColor=black&labelColor=111" alt="Three.js">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white&labelColor=111" alt="FastAPI">
  <img src="https://img.shields.io/badge/licence-MIT-c8ff4d?labelColor=111" alt="MIT licence">
</p>

<p align="center">
  <a href="#-see-it-in-action">Demo</a> ·
  <a href="#-highlights">Highlights</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-http-api">API</a> ·
  <a href="#-credits">Credits</a>
</p>

<p align="center"><sub>Tinkering Lab Winter Projects 2026 · Hardik Gautam</sub></p>

---

## 🎬 See it in action

https://github.com/user-attachments/assets/dfe9a489-ada8-4adf-a933-b36d4a40be2b

<p align="center"><sub>Recorded live: a 10-second sample of my voice, a new sentence typed in, and the clone speaking it.</sub></p>

**Online showcase:** [voice-cloning-studio-hg.vercel.app](https://voice-cloning-studio-hg.vercel.app) — explore the page, the example voices and the real-versus-clone samples.

---

## ✨ Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🎙️ Clone from ten seconds</h3>
      Record in the browser, upload a file, or pick an example voice. Type up to 400 characters and the studio speaks them in that voice, with an <b>expressiveness</b> control from calm to dramatic.
    </td>
    <td width="50%" valign="top">
      <h3>📏 Measured, not claimed</h3>
      Four open-source models were benchmarked on held-out sentences. The studio's model, <b>Chatterbox</b>, closes <b>78%</b> of the gap between a stranger's voice and the speaker's own.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h3>🌌 A 3D voice stage</h3>
      Two particle spheres, one for the voice sample and one for the clone, move with the sound. Results show a similarity gauge, A/B playback, and both voices as <b>3D Mel-spectrogram landscapes</b>.
    </td>
    <td valign="top">
      <h3>🛡️ Built to be used responsibly</h3>
      A consent step before every clone, an inaudible <b>AudioSeal watermark</b> on every output, and a built-in detector. <b>0 of 4,528</b> real recordings were flagged as AI.
    </td>
  </tr>
</table>

---

## 🖥️ The studio

<p align="center">
  <img src="assets/readme/hero.jpg" alt="Resonance home page" width="100%">
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/readme/studio-record.jpg" alt="Step 1: record a voice"></td>
    <td width="50%"><img src="assets/readme/studio-words.jpg" alt="Step 2: write the words"></td>
  </tr>
  <tr>
    <td align="center"><b>1 · Record a voice</b><br><sub>3 to 15 seconds from the microphone, a file or an example</sub></td>
    <td align="center"><b>2 · Write the words</b><br><sub>Any sentence, or one of the suggestions</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/readme/studio-result.jpg" alt="Result: voice match and 3D spectrograms" width="100%">
  <br><b>3 · Listen and compare</b><br><sub>Voice-match score, reference and clone side by side, and both voices as 3D Mel-spectrograms you can turn or flatten</sub>
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/readme/evidence.jpg" alt="Evidence section"></td>
    <td width="50%"><img src="assets/readme/detector.jpg" alt="Watermark detector"></td>
  </tr>
  <tr>
    <td align="center"><b>Evidence</b><br><sub>Real recordings next to their clones, plus accent and noise results</sub></td>
    <td align="center"><b>Detector</b><br><sub>Drop any audio file to check it for the studio's watermark</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/readme/themes.jpg" alt="Graphite, Aurora and Orchid themes" width="100%">
  <br><b>Three themes</b> · Graphite (default), Aurora and Orchid
</p>

---

## 📊 Results

<p align="center">
  <img src="assets/readme/results.png" alt="Speaker similarity by model" width="100%">
</p>

| System | Speaker similarity (95% CI) | Gap closed | Word error rate |
| :--- | :--- | ---: | ---: |
| Real recording, same speaker | 0.684 | 100% | 1.3% |
| 🥇 **Chatterbox** (used in the studio) | **0.552 (0.540–0.566)** | **78%** | **2.5%** |
| XTTS-v2 | 0.443 (0.427–0.457) | 59% | 2.8% |
| OpenVoice V2 (best of 8 settings) | 0.225 (0.209–0.241) | 23% | 4.5% |
| Real recording, different speaker | 0.089 | 0% | — |

<details>
<summary><b>How these numbers were measured</b></summary>

- **Speaker similarity** is the cosine between ECAPA speaker embeddings of a clone and of the speaker's real recordings of *other* sentences the model never heard. It is averaged over 4 CMU ARCTIC speakers × 30 held-out sentences, from a 10-second voice sample.
- **Gap closed** places that score between a different person (0%) and the speaker's own recordings (100%).
- **Word error rate** comes from transcribing each clone with faster-whisper and comparing it with the text it was asked to say.
- **Chatterbox vs XTTS-v2:** +0.110 (95% CI +0.095 to +0.124), paired over the same sentences, and ahead on every speaker. It also leads on Indian, Scottish and Canadian English speakers (+0.124) and on noisy voice samples (+0.08 to +0.11).
- **Tuning:** 7 alternative generation settings for XTTS-v2 and 8 settings for OpenVoice V2 were tried on separate tuning sentences; the published defaults were kept.
- **Watermark:** AudioSeal flagged 0 of 4,528 real recordings, and it survives resampling, MP3, Opus and light noise.
- Full tables and method: [week2/README.md](week2/README.md), [experiments/README.md](experiments/README.md) and `figures/results_table.md`.

</details>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A["🎙️ Voice sample<br/>3–15 s"] --> B["Input checks<br/>format · silence · speech length"]
    T["⌨️ Text"] --> C
    K["✅ Consent"] --> C
    B --> C["Chatterbox<br/>zero-shot cloning"]
    C --> D["AudioSeal<br/>watermark + AI tag"]
    D --> E["ECAPA<br/>voice match score"]
    E --> F["🎧 Clone + 3D spectrograms<br/>in the web studio"]
```

| Layer | What it does |
| :--- | :--- |
| **Web app** (`voiceclone/webapp/`) | Single-page app in plain HTML, CSS and JavaScript, no build step. Three.js voice stage, three-step flow, result view, evidence, detector and themes |
| **Server** (`voiceclone/web.py`, `voiceclone/api.py`) | FastAPI: the web app's routes, a versioned HTTP API, background jobs with progress, rate limits and optional API keys |
| **Pipeline** (`voiceclone/service.py`) | Checks the input, clones sentence by sentence, watermarks, scores the match and builds the spectrograms |
| **Analysis** (`voiceclone/analysis.py`, `metrics.py`) | FFT, Mel-spectrograms, pitch, speaker similarity and word error rate |

---

## 🚀 Quick start

```bash
git clone https://github.com/gautamhardik/Resonance.git
cd Resonance
python -m venv .venv && .venv\Scripts\activate          # Python 3.11
pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
python week3/studio.py                                    # open http://127.0.0.1:8000
```

The first run downloads Chatterbox from Hugging Face (`ResembleAI/chatterbox`). Models load when the server starts, so the first clone is ready to go.

**Run with Docker**

```bash
docker build -t resonance .
docker run -p 8000:8000 -v resonance-models:/home/app/.cache resonance
```

**Run the tests**

```bash
pytest                      # add -m "not slow" to skip the tests that load models
```

CI runs lint and the test suite on every push, then builds the Docker image and checks that the API starts.

---

## 🔌 HTTP API

Interactive docs are served at `/docs`.

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/consent` | Returns a short phrase for the speaker to read aloud |
| `POST /v1/clone` | Voice sample + consent recording + text → watermarked WAV |
| `POST /v1/detect` | Checks any audio file for the studio's watermark |

- **Spoken consent:** the API checks both the words and the voice of the consent recording.
- **Protection:** 20 MB upload cap, 20 clones per client per hour, optional `X-API-Key` (`VOICECLONE_API_KEYS`).
- **Logs:** one JSON line per request, with a request ID and a hashed client ID.

---

## 🗂️ Repository map

| Folder | What it holds |
| :--- | :--- |
| `voiceclone/` | The installable package: analysis, input checks, metrics, synthesis, consent, watermark, pipeline, API and the web app |
| `week1/` | `analyze.py`: plots a clip or compares speakers |
| `week2/` | Evaluation set builder and the Kaggle notebooks for XTTS-v2 and OpenVoice V2 |
| `week3/` | Scoring, comparison charts and `studio.py`, which starts the app |
| `week4/` | Watermark evaluation and the showcase assets |
| `experiments/` | Model checks: settings grid, Chatterbox benchmark on US, accented and noisy sets |
| `scripts/` | Dataset quality report |
| `site/` | Static showcase page with audio samples |
| `tests/` | pytest suite |
| `figures/` | Plots and generated result tables |

---

## 📚 Data

[CMU ARCTIC](http://festvox.org/cmu_arctic/): speakers clb, slt, bdl and rms (US English) for the main benchmark, plus ksp (Indian English), awb (Scottish English) and jmk (Canadian English) for the accent check. The evaluation set is on Kaggle as `hardikgautam25/cmu-arctic-voice-clone-eval`; rebuild it locally with `python week2/build_eval_set.py`.

---

## 🙏 Credits

**This project's own work:** the evaluation set and method (held-out similarity, baselines, confidence intervals), the analysis and scoring code, the Kaggle notebooks, the web app and its design, the API and pipeline, the watermark integration and its evaluation, and the tests.

**Built on:**
- [Chatterbox](https://github.com/resemble-ai/chatterbox) by Resemble AI (MIT): the cloning model
- [AudioSeal](https://github.com/facebookresearch/audioseal) by Meta (MIT): the watermark
- [SpeechBrain ECAPA](https://speechbrain.github.io/): speaker similarity
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): transcription
- [Three.js](https://threejs.org/) (MIT): the 3D stage; fonts Geist, Instrument Serif and JetBrains Mono (SIL OFL 1.1)
- XTTS-v2 by Coqui ([CPML](https://coqui.ai/cpml)) and OpenVoice V2 by MyShell (MIT): benchmark comparisons
- The CMU ARCTIC databases, Carnegie Mellon University

---

## 📄 Licence

The project's own code is under the [MIT licence](LICENSE). The models, libraries and recordings it uses keep their own licences (see Credits).

<p align="center"><sub>Made by Hardik Gautam · Tinkering Lab Winter Projects 2026</sub></p>
