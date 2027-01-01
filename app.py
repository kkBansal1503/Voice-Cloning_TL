import functools, os, re, tempfile

import json, time
import gradio as gr
from spellchecker import SpellChecker
import librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
from audioseal import AudioSeal
from faster_whisper import WhisperModel
from TTS.api import TTS

os.environ["COQUI_TOS_AGREED"] = "1"  # accepts the XTTS-v2 non-commercial license
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
whisper = WhisperModel("base", device="cpu", compute_type="int8")
generator = AudioSeal.load_generator("audioseal_wm_16bits").eval()
detector = AudioSeal.load_detector("audioseal_detector_16bits").eval()

SUPPORTED = ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
             "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"]

# style: (speed, variation, pitch shift, loudness)
STYLES = {"Natural": (1.0, 0.75, 0.0, 1.0), "Calm": (0.9, 0.6, 0.0, 0.85),
          "Energetic": (1.15, 0.85, 0.0, 1.1), "Serious": (0.93, 0.5, 0.0, 1.0),
          "Storyteller": (0.88, 0.85, 0.0, 1.0), "Shopkeeper": (1.12, 0.85, 0.0, 1.2),
          "News reader": (1.05, 0.5, 0.0, 1.0)}
PAUSES = {"Storyteller": 0.6, "Calm": 0.4, "Serious": 0.4}


@functools.lru_cache(maxsize=32)
def detect_language(path):
    _, info = whisper.transcribe(librosa.load(path, sr=16000)[0])
    code = {"zh": "zh-cn", "ur": "hi"}.get(info.language, info.language)
    if code not in SUPPORTED:
        raise gr.Error(f"Detected '{code}', which the voice model doesn't support.")
    return code


def spectrogram(path, title):
    y, sr = librosa.load(path, sr=None)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    librosa.display.specshow(librosa.power_to_db(mel, ref=np.max),
                             sr=sr, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title(title)
    plt.close(fig)
    return fig


LATENTS = {}


def synthesize(text, ref, language, speed, temperature, key):
    model = tts.synthesizer.tts_model
    cfg = model.config
    sr = tts.synthesizer.output_sample_rate
    if key not in LATENTS:
        LATENTS[key] = model.get_conditioning_latents(
            audio_path=[ref],
            gpt_cond_len=cfg.gpt_cond_len,
            gpt_cond_chunk_len=cfg.gpt_cond_chunk_len,
            max_ref_length=cfg.max_ref_len)
    latent, speaker = LATENTS[key]
    pieces = []
    parts = re.split(r"\[pause (\d(?:\.\d)?)s\]", text)
    for i, part in enumerate(parts):
        if i % 2:
            gap = int(sr * float(part))
            pieces.append(np.zeros(gap, dtype="float32"))
        elif re.search(r"\w", part):
            result = model.inference(
                part.strip(), language, latent, speaker,
                speed=speed, temperature=temperature,
                repetition_penalty=5.0,
                enable_text_splitting=True)
            pieces.append(np.asarray(result["wav"], dtype="float32"))
    if not pieces:
        raise gr.Error("Type some text to speak.")
    return np.concatenate(pieces), sr


def clone(agreed, voice, text, style, speed, pitch, volume, fmt,
          denoise, consent, history):
    if not agreed:
        raise gr.Error("Please accept the terms first.")
    if not consent:
        raise gr.Error("Confirm that you have permission to clone this voice.")
    if not voice:
        raise gr.Error("Upload or record a voice sample.")
    if not text or not text.strip():
        raise gr.Error("Type some text to speak.")

    language = CHOSEN.get(voice) or detect_language(voice)
    work = tempfile.mkdtemp()
    ref = os.path.join(work, "reference.wav")
    name = f"clip_{len(history) + 1}_{style.replace(' ', '_')}.{fmt.lower()}"
    out = os.path.join(work, name)

    y, sr = librosa.load(voice, sr=None)
    if denoise:
        y = nr.reduce_noise(y=y, sr=sr)
    sf.write(ref, y, sr)

    style_speed, temperature, style_pitch, loudness = STYLES[style]
    if style in PAUSES:
        text = re.sub(r"([.!?।])\s+", rf"\1 [pause {PAUSES[style]}s] ", text)
    audio, sr = synthesize(text, ref, language, speed * style_speed, temperature, (voice, denoise))
    if style_pitch + pitch:
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=style_pitch + pitch)
    audio = audio * volume * loudness
    audio = (audio * min(1.0, 0.95 / (np.abs(audio).max() + 1e-9))).astype("float32")

    wav = torch.from_numpy(audio)[None, None, :]
    with torch.no_grad():
        marked = wav + generator.get_watermark(wav)
    sf.write(out, marked[0, 0].numpy(), sr)

    saved, _ = sf.read(out, dtype="float32")
    with torch.no_grad():
        score, _ = detector.detect_watermark(torch.from_numpy(saved)[None, None, :])

    history = [out] + history[:4]
    return (out, None, None,
            f"Language: {language} | Style: {style} | Watermark score: {float(score):.2f}",
            history, history)


SPELL_LANGS = {"en", "es", "fr", "de", "it", "pt", "ru", "nl", "ar"}
IGNORE = {"hmm", "umm", "haha", "wow", "oh", "well"}
CHOSEN = {}

def on_voice(voice):
    code = None
    if voice:
        try:
            code = detect_language(voice)
        except gr.Error as e:
            gr.Warning(str(e))
    return gr.update(value=code), gr.update(interactive=code is not None)


def set_language(voice, lang):
    if voice and lang:
        CHOSEN[voice] = lang


# instant autocorrect: runs fully in the browser, so there is no server delay
LOAD_JS = r"""(data) => {
  const list = data ? JSON.parse(data) : [];
  window.dictLang = list.length ? list[0] : null;
  window.rank = new Map(list.slice(1).map((w, i) => [w, i]));
  window.letters = [...new Set(list.slice(1, 5000).join(''))].filter(c => /\p{L}/u.test(c));
  if (window.fixerOn) return;
  window.fixerOn = true;
  const short = {dont: "don't", cant: "can't", im: "I'm", ive: "I've", isnt: "isn't",
    doesnt: "doesn't", didnt: "didn't", youre: "you're", thats: "that's", whats: "what's",
    arent: "aren't", wasnt: "wasn't", couldnt: "couldn't", wouldnt: "wouldn't",
    shouldnt: "shouldn't", i: "I"};
  const keep = new Set(['hmm', 'umm', 'haha', 'wow', 'oh', 'well']);
  const closest = (w) => {
    let best = null, score = Infinity;
    const test = (c) => { const r = window.rank.get(c); if (r < score) { best = c; score = r; } };
    for (let i = 0; i <= w.length; i++) {
      const a = w.slice(0, i), b = w.slice(i);
      if (b) test(a + b.slice(1));
      if (b.length > 1) test(a + b[1] + b[0] + b.slice(2));
      for (const c of window.letters) { test(a + c + b); if (b) test(a + c + b.slice(1)); }
    }
    return best;
  };
  const mine = (e) => e.target.matches && e.target.matches('#tts_text textarea');
  const on = () => document.querySelector('#fix_on input')?.checked && window.dictLang;
  document.addEventListener('input', (e) => {
    if (!mine(e) || !e.inputType || !/^insert(Text|LineBreak|CompositionText)/.test(e.inputType) || !on()) return;
    const box = e.target, end = box.selectionStart, typed = box.value.slice(0, end);
    const m = typed.match(/([\p{L}\p{M}'’]+)([\s.,!?;:])$/u);
    if (!m || typed.lastIndexOf('[') > typed.lastIndexOf(']')) return;
    const word = m[1], low = word.toLowerCase(), start = end - m[0].length;
    const before = typed.slice(0, start).trimEnd();
    const first = !before || /[.!?\]]$/.test(before);
    const capital = word[0] !== low[0];
    let fixed = word;
    if (window.dictLang === 'en' && Object.hasOwn(short, low)) fixed = short[low];
    else if (word.length > 2 && !/['’]/.test(word) && !keep.has(low) && !window.rank.has(low)
             && !(capital && !first) && word !== word.toUpperCase()) fixed = closest(low) || word;
    if (fixed !== word && capital) fixed = fixed[0].toUpperCase() + fixed.slice(1);
    if (first) fixed = fixed[0].toUpperCase() + fixed.slice(1);
    if (fixed === word || window.skip === start + ':' + word) return;
    box.setRangeText(fixed, start, start + word.length, 'preserve');
    window.lastFix = {start, word, fixed, end: box.selectionStart};
  }, true);
  // backspace right after a correction brings your own spelling back
  document.addEventListener('keydown', (e) => {
    const f = window.lastFix, box = e.target;
    if (e.key !== 'Backspace' || !f || !mine(e) || box.selectionStart !== f.end
        || box.selectionEnd !== f.end || box.value.substr(f.start, f.fixed.length) !== f.fixed) return;
    e.preventDefault();
    window.skip = f.start + ':' + f.word;
    window.lastFix = null;
    box.setRangeText(f.word, f.start, f.start + f.fixed.length, 'preserve');
    box.dispatchEvent(new Event('input', {bubbles: true}));
  }, true);
}"""

START_BAR = r"""(eta) => {
  const bar = document.querySelector('#bar'), fill = bar.firstElementChild,
        label = bar.lastElementChild, total = Number(eta), begin = Date.now();
  bar.style.display = 'block';
  clearInterval(window.barTimer);
  window.barTimer = setInterval(() => {
    const t = (Date.now() - begin) / 1000;
    let pct;
    if (!total) {  // nothing measured yet: sliding bar, no countdown
      fill.style.width = '25%';
      fill.style.marginLeft = (t * 40 % 75) + '%';
      label.textContent = `Generating... ${Math.floor(t)} s (learning your speed)`;
      return;
    }
    // up to 90% at the expected time, then keep creeping so it never looks stuck
    pct = t < total ? 90 * t / total : 90 + 9 * (1 - Math.exp(-(t - total) / total));
    fill.style.marginLeft = '0';
    fill.style.width = pct + '%';
    label.textContent = t < total ? `Generating... about ${Math.ceil(total - t)} s left`
                                  : `Taking longer than expected... ${Math.floor(t)} s`;
  }, 100);
}"""

STOP_BAR = """() => {
  clearInterval(window.barTimer);
  document.querySelector('#bar').style.display = 'none';
}"""

BAR_HTML = ("<div id='bar' style='display:none'><div style='height:10px;width:0;border-radius:5px;"
            "background:#9333ea'></div><p style='margin:6px 0;color:#a1a1aa'></p></div>")


@functools.lru_cache(maxsize=None)
def word_list(lang):
    if lang not in SPELL_LANGS:
        return ""
    words = SpellChecker(language=lang).word_frequency.dictionary.most_common(80000)
    return json.dumps([lang] + [w for w, _ in words])


TIMING_FILE = "timings.json"
try:
    with open(TIMING_FILE) as f:
        RUNS = json.load(f)  # [characters, seconds, was it a new voice]
except (OSError, ValueError):
    RUNS = []
SEEN_VOICES = set()


def spoken_chars(text):
    return len(re.sub(r"\[pause [^\]]*\]", "", text or "").strip())


def predict(chars, voice):
    """Seconds = fixed part + per-character part, learned from recent clips."""
    if not RUNS or not chars:
        return 0
    normal = [r for r in RUNS if not r[2]][-10:] or RUNS[-10:]
    x = np.array([r[0] for r in normal], float)
    y = np.array([r[1] for r in normal], float)
    per_char, fixed = y.sum() / x.sum(), 0.0
    if len(set(x)) >= 3 and np.ptp(x) >= 40:
        a, b = np.polyfit(x, y, 1)
        if a > 0 and b >= 0:
            per_char, fixed = a, b
    seconds = fixed + per_char * chars
    if voice not in SEEN_VOICES:  # a new voice needs extra preparation
        extra = [r[1] - (fixed + per_char * r[0]) for r in RUNS if r[2]][-5:]
        if extra:
            seconds += max(0.0, float(np.median(extra)))
    return max(1, round(float(seconds)))


def estimate(text, voice):
    return str(predict(spoken_chars(text), voice))


def count_text(text, voice):
    info = f"{len(text)} / 500 characters"
    if not spoken_chars(text):
        return info
    seconds = predict(spoken_chars(text), voice)
    if not seconds:
        return info + " · Time estimate appears after your first clip"
    return info + f" · Estimated time: about {seconds} s"


def timed_run(*args):
    voice, text = args[1], args[2]
    new_voice = voice not in SEEN_VOICES
    start = time.time()
    result = run(*args)
    RUNS.append([spoken_chars(text), round(time.time() - start, 2), new_voice])
    del RUNS[:-30]
    SEEN_VOICES.add(voice)
    try:
        with open(TIMING_FILE, "w") as f:
            json.dump(RUNS, f)
    except OSError:
        pass
    return result


def insert(text, item):
    return f"{text.rstrip()} {item} ".lstrip()


def waveforms(original, cloned):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4), layout="constrained")
    for ax, path, title in zip(axes, [original, cloned], ["Original", "Cloned"]):
        y, sr = librosa.load(path, sr=None)
        librosa.display.waveshow(y, sr=sr, ax=ax, color="#9333ea")
        ax.set_title(title)
    plt.close(fig)
    return fig


def check_length(path):
    if path and librosa.get_duration(path=path) < 6:
        gr.Warning("This voice sample is very short (under 6 seconds). "
                   "The result may sound less like the speaker or contain errors.")


def run(agreed, voice, text, style, speed, pitch, volume, fmt, denoise,
        history, records):
    out, _, _, info, history, _ = clone(agreed, voice, text, style, speed, pitch,
                                        volume, fmt, denoise, agreed, history)
    ref = os.path.join(os.path.dirname(out), "reference.wav")
    records = [{"out": out, "ref": ref, "info": info, "text": text}] + records[:4]

    updates = [out, history, records]
    for i in range(5):
        r = records[i] if i < len(records) else None
        title = r["text"][:45] if r else ""
        updates += [gr.update(visible=r is not None),
                    gr.update(value=r["out"] if r else None, label=title or "Clip"),
                    gr.update(open=False), "", None, None, None]
    return updates


def details_for(i):
    def show(records):
        r = records[i]
        return (r["info"], waveforms(r["ref"], r["out"]),
                spectrogram(r["ref"], "Original voice"),
                spectrogram(r["out"], "Cloned voice"))
    return show


CSS = """<style>
:root, .dark, .gradio-container {
  --body-background-fill:#0f0f12 !important; --background-fill-primary:#1b1b20 !important;
  --background-fill-secondary:#222228 !important; --block-background-fill:#17171b !important;
  --block-border-color:#2c2c34 !important; --border-color-primary:#2c2c34 !important;
  --input-background-fill:#121216 !important; --body-text-color:#f4f4f5 !important;
  --body-text-color-subdued:#a1a1aa !important; --block-label-text-color:#d4d4d8 !important;
  --block-title-text-color:#d4d4d8 !important; --block-label-background-fill:#222228 !important;
  --button-secondary-background-fill:#222228 !important;
  --button-secondary-background-fill-hover:#2c2c34 !important;
  --button-secondary-text-color:#f4f4f5 !important;
  --checkbox-label-background-fill:#222228 !important;
  --checkbox-label-text-color:#f4f4f5 !important;
  --color-accent:#9333ea !important; --slider-color:#9333ea !important;
}
.gradio-container {max-width:1150px !important; margin:auto !important;}
.panel {background:#1b1b20; border:1px solid #2c2c34; border-radius:18px; padding:20px;}
.step {font-size:22px; font-weight:700; color:#f4f4f5;}
.step span {display:inline-block; width:32px; height:32px; line-height:32px;
  text-align:center; border-radius:50%; background:#9333ea; color:white;
  font-size:15px; margin-right:10px;}
button.primary {background:#9333ea !important; color:white !important;
  border:none !important; border-radius:14px !important;}
#gate {position:fixed; inset:0; z-index:1000; background:rgba(0,0,0,.75);
  justify-content:center; align-items:center; padding:16px;}
#card {flex-grow:0 !important; width:100%; max-width:480px; padding:24px;
  border-radius:18px; background:#1b1b20; max-height:90vh; overflow:auto;}
</style>"""

NOTICE = """## Before you begin
By selecting **I agree**, you confirm that:

* You are at least 18 years of age.
* You know you are using an AI system that generates synthetic speech.
* You will only clone your own voice, or a voice you have permission to use.
* **Privacy:** your recording is processed to create the audio and may be stored
  temporarily on the machine running this demo. The public link passes through Gradio's servers.
"""

with gr.Blocks(title="Voice Cloning Studio") as demo:
    gr.HTML(CSS + "<div class='step'>🎙️ Voice Cloning Studio</div>")
    agreed = gr.State(False)
    history = gr.State([])
    records = gr.State([])

    with gr.Column(elem_id="gate") as gate:
        with gr.Column(elem_id="card"):
            gr.Markdown(NOTICE)
            permission = gr.Checkbox(label="This is my voice, or I have the speaker's permission")
            agree = gr.Button("I agree", variant="primary", interactive=False)

    with gr.Row():
        with gr.Column(elem_classes="panel"):
            gr.HTML("<div class='step'><span>1</span>Clone your voice</div>")
            voice = gr.Audio(sources=["upload", "microphone"], type="filepath",
                             label="Voice sample (6 to 30 seconds)")
            denoise = gr.Checkbox(value=True, label="Reduce background noise")

        with gr.Column(elem_classes="panel"):
            gr.HTML("<div class='step'><span>2</span>Turn text into your voice</div>")
            lang = gr.Dropdown(SUPPORTED, value=None, label="Language (detected, you can change it)")
            fix_on = gr.Checkbox(value=True, label="Autocorrect", elem_id="fix_on")
            words = gr.Textbox(visible=False)
            eta = gr.Textbox(visible=False)
            text = gr.Textbox(show_label=False, lines=6, max_length=500, interactive=False, elem_id="tts_text",
                              placeholder="Type in the same language as your sample")
            count = gr.Markdown("0 / 500 characters")
            with gr.Row():
                pause = gr.Dropdown(["0.5s", "1s", "2s"], value="1s", label="Pause")
                word = gr.Dropdown(["Hmm,", "Wow!", "Oh!", "Well,", "Haha,", "Umm,"],
                                   value="Hmm,", label="Interjection")
                style = gr.Dropdown(list(STYLES), value="Natural", label="Style")
            with gr.Row():
                add_pause = gr.Button("⏸ Insert pause", size="sm")
                add_word = gr.Button("💬 Insert interjection", size="sm")
                clear_text = gr.Button("🗑 Clear text", size="sm")
            with gr.Accordion("⚙ Detailed settings", open=False):
                speed = gr.Slider(0.7, 1.3, value=1.0, step=0.1, label="Speed")
                pitch = gr.Slider(-3, 3, value=0, step=0.5, label="Pitch (semitones)")
                volume = gr.Slider(0.5, 1.5, value=1.0, step=0.1, label="Volume")
                fmt = gr.Radio(["WAV", "MP3"], value="WAV", label="Download format")
            button = gr.Button("✨ Generate speech", variant="primary", size="lg")
            gr.HTML(BAR_HTML)
            audio = gr.Audio(label="Latest clip (AI-generated)", type="filepath")

    slots = []
    with gr.Column(elem_classes="panel"):
        gr.HTML("<div class='step'><span>3</span>History</div>")
        for i in range(5):
            with gr.Column(visible=False) as box:
                player = gr.Audio(label="Clip", type="filepath")
                with gr.Accordion("Detailed view", open=False) as drop:
                    info = gr.Textbox(label="Details")
                    wave = gr.Plot(label="Waveforms")
                    with gr.Row():
                        spec_a = gr.Plot(label="Original spectrogram")
                        spec_b = gr.Plot(label="Cloned spectrogram")
            drop.expand(details_for(i), records, [info, wave, spec_a, spec_b])
            slots += [box, player, drop, info, wave, spec_a, spec_b]

    agree.click(lambda ok: (ok, gr.update(visible=not ok)), permission, [agreed, gate])
    permission.change(lambda ok: gr.update(interactive=ok), permission, agree)
    voice.change(check_length, voice, None)
    add_pause.click(lambda t, p: insert(t, f"[pause {p}]"), [text, pause], text)
    add_word.click(insert, [text, word], text)
    clear_text.click(lambda: "", None, text)
    text.change(count_text, [text, voice], count, show_progress="hidden")
    text.change(estimate, [text, voice], eta, show_progress="hidden")
    voice.change(estimate, [text, voice], eta, show_progress="hidden")
    voice.change(count_text, [text, voice], count, show_progress="hidden")
    lang.change(word_list, lang, words, show_progress="hidden").then(None, words, None, js=LOAD_JS)
    voice.change(on_voice, voice, [lang, text])
    lang.change(set_language, [voice, lang], None)
    button.click(None, eta, None, js=START_BAR)
    button.click(timed_run, [agreed, voice, text, style, speed, pitch, volume, fmt,
                       denoise, history, records],
                 [audio, history, records] + slots,
                 show_progress="hidden").then(None, None, None, js=STOP_BAR).then(
        count_text, [text, voice], count).then(estimate, [text, voice], eta)

demo.launch(share=False, debug=True, show_error=True)
