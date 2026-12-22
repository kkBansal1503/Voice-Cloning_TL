// Page logic: the three-step studio, clone jobs, the result view, the example pairs,
// the watermark detector, and the scroll choreography of the 3D stage.
import { analyserFor, drawPeaks, liveWave, peaksOf, record } from "/static/js/audio.js";
import { THEMES, applyTheme, currentTheme } from "/static/js/themes.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const root = document.documentElement;
// When the page is hosted apart from the model server, every /web/ address goes to that server.
const API_SETTING = (document.querySelector('meta[name="voiceclone-api"]')?.content || "").replace(/\/$/, "");
// "showcase": a static copy of the page (e.g. on Vercel) with no model server; examples come from /static/samples.
const SHOWCASE = API_SETTING === "showcase";
const API_BASE = SHOWCASE ? "" : API_SETTING;
const SHOWCASE_NOTE = "This online version is a showcase. Cloning and the detector run on the local studio (python week3/studio.py); the demo video shows them live.";
const remote = (url) => {
  if (!url) return url;
  if (SHOWCASE && url.startsWith("/web/samples/")) return url.replace("/web/samples/", "/static/samples/");
  return url.startsWith("/web/") ? API_BASE + url : url;
};
let ICE = "#7fe3ff", EMBER = "#ff8a4c";       // the two voice colours; a theme may change them

// ---------------------------------------------------------------- stage (3D) ----
// If WebGL is missing the page still works; a stand-in with the same methods is used.
let scene = { setLayout() {}, setMode() {}, setProgress() {}, setScroll() {}, feed() {}, flash() {}, worldAt: () => null, onFirstFrame: (fn) => fn() };
let viz = null;
async function bootStage() {
  try {
    const [{ createScene }, v] = await Promise.all([import("/static/js/scene.js"), import("/static/js/viz.js")]);
    viz = v;
    scene = createScene($("#stage"));
    window.voiceStage = scene;                                   // handy in the browser console
  } catch (e) {
    console.warn("3D stage unavailable:", e);
    root.classList.add("no-webgl");
    try { viz = await import("/static/js/viz.js"); } catch { /* flat views need it too; the result falls back to numbers */ }
  }
  const pct = $("#loadPct"); let shownPct = 0;
  const counting = setInterval(() => { shownPct = Math.min(96, shownPct + Math.max(1, (96 - shownPct) * 0.12)); pct.textContent = Math.round(shownPct); }, 70);
  const ready = () => {
    if (root.classList.contains("ready")) return;
    clearInterval(counting); pct.textContent = "100";
    root.classList.add("ready"); setTimeout(() => root.classList.add("settled"), 2400);
    pendingCounts.splice(0).forEach(countUp);
  };
  scene.onFirstFrame(() => setTimeout(ready, 250));
  setTimeout(ready, 4000);                                      // never leave the loader up
}

// ---------------------------------------------------------------- helpers ----
async function api(path, options) {
  let res;
  if (SHOWCASE) {
    if (path !== "/web/api/config") throw new Error(SHOWCASE_NOTE);
    path = "/static/showcase.json";
  }
  try { res = await fetch(remote(path), options); } catch {
    throw new Error(API_BASE ? "The voice model server is not reachable. It may be waking up: try again in a minute." : "The studio server is not reachable. Check that it is still running.");
  }
  if (!res.ok) {
    let msg = `The server answered with an error (${res.status}).`;
    try { const j = await res.json(); msg = j.error || (typeof j.detail === "string" ? j.detail : msg); } catch { /* keep the generic message */ }
    throw new Error(msg);
  }
  return res.json();
}
const fmt = (s) => `${s.toFixed(1)} s`;
let toastTimer = 0;
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 4200);
}

// ---------------------------------------------------------------- state ----
const state = {
  config: { max_text_chars: 400, require_spoken_consent: false, samples: [], pairs: [], scale: { same: 0.68, different: 0.09 } },
  step: 0, ref: null, challenge: null, consentBlob: null, busy: false, result: null, recording: null, pairPlaying: false,
};

// ---------------------------------------------------------------- one shared player ----
const player = $("#player");
if (API_BASE) player.crossOrigin = "anonymous";      // so the stage can read the sound of clips from the model server
let playing = null;
function stopPlayback() { if (!player.paused) player.pause(); }
function play(url, which, btn, onTime) {
  if (playing && playing.btn === btn && !player.paused) { player.pause(); return; }
  stopPlayback();
  if (player.dataset.src !== url) { player.src = url; player.dataset.src = url; } else player.currentTime = 0;
  const analyser = analyserFor(player);
  scene.feed(which, analyser); scene.feed(which === "ref" ? "clone" : "ref", null);
  playing = { btn, which, onTime, analyser };
  btn.classList.add("is-playing");
  player.play().catch(() => toast("The browser blocked playback. Click play again."));
  refreshMode();
}
function playbackEnded() {
  if (!playing) return;
  playing.btn.classList.remove("is-playing"); playing.onTime && playing.onTime(0);
  scene.feed(playing.which, null);
  playing = null; state.pairPlaying = false; refreshMode();
  if (!queued && !player.ended) resetHeroPlay();
}
let queued = null;                        // the hero button plays two clips in a row
player.addEventListener("pause", playbackEnded);
player.addEventListener("ended", playbackEnded);
player.addEventListener("ended", () => {
  const next = queued; queued = null;
  if (next) setTimeout(next, 450); else resetHeroPlay();
});
function resetHeroPlay() { const t = $("#heroPlayText"); if (t) t.textContent = "Hear a voice, then its clone"; }
function wireHeroPlay() {
  const pair = state.config.pairs[0], btn = $("#heroPlay");
  if (!pair) return;
  btn.hidden = false;
  btn.addEventListener("click", () => {
    if (playing && playing.btn === btn) { queued = null; stopPlayback(); resetHeroPlay(); return; }
    const say = (url, which, label) => { play(url, which, btn, null); state.pairPlaying = true; refreshMode(); $("#heroPlayText").textContent = label; };
    queued = () => say(pair.clone, "clone", "Now its clone");
    say(pair.real, "ref", "A real voice");
  });
}
player.addEventListener("timeupdate", () => { if (playing?.onTime && player.duration) playing.onTime(player.currentTime / player.duration); });

// ---------------------------------------------------------------- stage mode and layout ----
let currentSection = "hero";
function refreshMode() {
  let mode = "idle";
  if (state.busy) mode = "clone";
  else if (state.pairPlaying) mode = "pair";
  else if (state.result && currentSection === "studio") mode = "result";
  else if (state.recording) mode = "listen";
  scene.setMode(mode);
  const tag = $("#hudTag"), dot = $("i", tag), text = $("span", tag);
  dot.className = `dot ${state.busy ? "ember" : "ice"}`;
  text.textContent = state.busy ? "Building the clone" : state.result ? "Reference and clone" : state.recording ? "Listening" : state.ref ? `Reference · ${state.ref.name}` : "Waiting for a voice";
}

function updateLayout() {
  const mid = window.innerHeight / 2, sections = $$("main > section");
  let best = sections[0], bestD = Infinity;
  for (const s of sections) {
    const r = s.getBoundingClientRect(), d = mid < r.top ? r.top - mid : mid > r.bottom ? mid - r.bottom : 0;
    if (d < bestD) { bestD = d; best = s; }
  }
  if (best.id !== currentSection) {
    currentSection = best.id; refreshMode();
    $$(".nav nav a, .rail a").forEach((a) => a.classList.toggle("is-current", a.getAttribute("href") === `#${best.id}`));
    movePill();
  }
  const [x, y, scale, dim, warm = 0] = best.dataset.orb.split(",").map(Number);
  const layout = { x, y, scale, dim, warm };
  if (best.id === "studio" && scene.worldAt) {                // sit the orb in the middle of the stage column
    const hud = $("#hud").getBoundingClientRect();
    const w = scene.worldAt(hud.left + hud.width / 2, Math.max(window.innerHeight * 0.34, Math.min(window.innerHeight * 0.66, hud.top + hud.height / 2)));
    if (w && window.innerWidth > 980) { layout.x = w.x; layout.y = w.y; }
    if (state.busy || state.result) layout.scale = 0.82;
    if (state.busy) { layout.y += 0.95; layout.scale = 0.74; }                          // leave room for the progress read-out below the orbs
  }
  if (window.innerWidth <= 980 && best.id === "hero") layout.dim *= 0.55;   // on a phone the orb sits behind the headline
  scene.setLayout(layout);
  const max = document.documentElement.scrollHeight - window.innerHeight, read = max > 0 ? window.scrollY / max : 0;
  $("#nav").style.setProperty("--read", read.toFixed(4));
  scene.setScroll(read);
}
// The pill behind the navigation links sits under the hovered link, or else under the current section.
function movePill(link) {
  const nav = $("#navLinks"), target = link || $("a.is-current", nav);
  if (!target) { nav.style.setProperty("--io", 0); return; }
  nav.style.setProperty("--il", `${target.offsetLeft}px`); nav.style.setProperty("--iw", `${target.offsetWidth}px`); nav.style.setProperty("--io", 1);
}
let lastY = 0;
function onScroll() {
  const y = window.scrollY, nav = $("#nav");
  nav.classList.toggle("is-stuck", y > 30);
  nav.classList.toggle("is-hidden", y > 500 && y > lastY + 4);
  if (y < lastY - 4) nav.classList.remove("is-hidden");
  lastY = y; updateLayout();
}

// ---------------------------------------------------------------- studio: steps ----
function showError(msg) { const e = $("#error"); e.textContent = msg || ""; e.hidden = !msg; }
function stepValid(i) {
  if (i === 0) return state.ref ? "" : "Choose an example voice, record one, or upload a file.";
  if (i === 1) return $("#text").value.trim() ? "" : "Type the words you want spoken.";
  if (!$("#consent").checked) return "Tick the box to confirm you have the speaker's permission.";
  if (state.config.require_spoken_consent && !state.ref?.sample && !state.consentBlob) return "This studio requires spoken consent: get a phrase and record the speaker reading it.";
  return "";
}
function goStep(i) {
  showError("");
  for (let k = 0; k < i; k++) { const problem = stepValid(k); if (problem) { showError(problem); i = k; break; } }
  $$(".pane").forEach((p, k) => { p.classList.toggle("is-active", k === i); p.classList.toggle("is-left", k < i); });
  $$("#steps button").forEach((b, k) => { b.classList.toggle("is-active", k === i); b.classList.toggle("is-done", k < i); });
  state.step = i;
  $("#back").hidden = i === 0;
  $("#next span").textContent = i === 2 ? "Clone this voice" : "Next";
  if (i === 1) setTimeout(() => $("#text").focus({ preventScroll: true }), 350);
}

// ---------------------------------------------------------------- studio: the reference voice ----
async function setReference(ref) {
  stopPlayback();
  if (state.ref?.blobUrl) URL.revokeObjectURL(state.ref.blobUrl);
  state.ref = ref;
  if (ref.blob) { ref.blobUrl = URL.createObjectURL(ref.blob); ref.url = ref.blobUrl; }
  $("#chosen").hidden = false;
  $("#chosenName").textContent = ref.name; $("#chosenMeta").textContent = "";
  $("#refRedo").hidden = !ref.recorded;
  $$(".voice").forEach((v) => v.classList.toggle("is-selected", v.dataset.id === ref.sample));
  showError(""); refreshMode();
  try {
    const { peaks, seconds } = await peaksOf(ref.blob || ref.url);
    if (state.ref !== ref) return;
    ref.peaks = peaks; ref.seconds = seconds;
    $("#chosenMeta").textContent = fmt(seconds);
    drawPeaks($("#refWave"), peaks, ICE, 0);
    if (seconds < 3) showError("This sample is shorter than 3 seconds. The studio needs at least 3 seconds of speech.");
  } catch {
    if (state.ref === ref) { $("#chosenMeta").textContent = "preview unavailable"; drawPeaks($("#refWave"), null); }
  }
}
function clearReference() {
  stopPlayback();
  if (state.ref?.blobUrl) URL.revokeObjectURL(state.ref.blobUrl);
  state.ref = null;
  $("#chosen").hidden = true;
  $$(".voice").forEach((v) => v.classList.remove("is-selected"));
  showError(""); refreshMode();
}
function refTime(p) { if (state.ref?.peaks) drawPeaks($("#refWave"), state.ref.peaks, ICE, p); }

async function toggleRecording(button, label, maxSeconds, done, cancelButton = null, onCancel = null) {
  if (state.recording) { state.recording.finish(); return; }
  stopPlayback();
  let rec;
  try { rec = await record(); } catch (e) { showError(e.message); return; }
  showError("");
  const started = performance.now();
  scene.feed("ref", rec.analyser);
  button.classList.add("is-live"); button.setAttribute("aria-label", "Stop recording");
  const timer = setInterval(() => {
    const s = (performance.now() - started) / 1000;
    label.textContent = `Recording… ${s.toFixed(1)} s. Press again to stop.`;
    if (s >= maxSeconds) state.recording?.finish();
  }, 100);
  const end = () => {
    clearInterval(timer);
    const out = rec.stop();
    scene.feed("ref", null);
    button.classList.remove("is-live"); button.setAttribute("aria-label", "Start recording");
    if (cancelButton) cancelButton.hidden = true;
    state.recording = null; refreshMode();
    return out;
  };
  state.recording = {
    analyser: rec.analyser,
    finish() { done(end()); },
    cancel() { end(); onCancel?.(); },          // stop and throw the take away
  };
  if (cancelButton) cancelButton.hidden = false;
  refreshMode();
}

// ---------------------------------------------------------------- studio: cloning ----
async function startClone() {
  const problem = [0, 1, 2].map(stepValid).find(Boolean);
  if (problem) { showError(problem); return; }
  const form = new FormData();
  form.append("text", $("#text").value.trim());
  form.append("consent", "true");
  form.append("expressiveness", $("#expr").value);
  if (state.ref.sample) form.append("sample", state.ref.sample);
  else form.append("reference", state.ref.blob, state.ref.fileName || "reference.wav");
  if (state.consentBlob && state.challenge) { form.append("consent_recording", state.consentBlob, "consent.wav"); form.append("challenge_id", state.challenge); }
  stopPlayback(); showError("");
  state.busy = true; root.classList.add("is-cloning"); state.result = null; $("#result").hidden = true;
  $("#console").inert = true; $("#console").style.opacity = 0.55;
  $("#hudProgress").hidden = false; setProgress(0, "Sending the voice sample");
  scene.setProgress(0); refreshMode(); updateLayout();
  const started = performance.now();
  const clock = setInterval(() => { $("#elapsed").textContent = `${Math.round((performance.now() - started) / 1000)} s`; }, 500);
  try {
    const { job_id } = await api("/web/api/clone", { method: "POST", body: form });
    state.challenge = null; state.consentBlob = null; resetSpoken();
    let job, speakStart = null;
    for (;;) {
      await new Promise((r) => setTimeout(r, 650));
      job = await api(`/web/api/jobs/${job_id}`);
      if (job.status === "error") throw new Error(job.message);
      // The server reports progress per sentence; inside a sentence, creep forward by its time estimate.
      let p = job.progress;
      if (job.message.startsWith("Speaking") && job.estimate_s) {
        speakStart ??= performance.now();
        p = Math.max(p, 0.15 + 0.6 * Math.min(0.96, (performance.now() - speakStart) / 1000 / job.estimate_s));
      }
      setProgress(p, job.message);
      if (job.status === "done") break;
    }
    sessionStorage.setItem("lastClone", JSON.stringify({ job: job_id, sample: state.ref.sample || null }));
    finishClone(job.result);
  } catch (e) {
    showError(e.message);
  } finally {
    clearInterval(clock);
    state.busy = false; root.classList.remove("is-cloning"); $("#console").inert = false; $("#console").style.opacity = "";
    $("#hudProgress").hidden = true; refreshMode(); updateLayout();
  }
}
let shown = 0, shownTarget = 0, shownRaf = 0;
function setProgress(p, message) {
  shownTarget = Math.max(0, Math.min(1, p));
  if (shownTarget < shown) shown = shownTarget;
  $("#pctMsg").textContent = message.replace(/ \(about.*\)$/, "");
  $("#pctBar").style.transform = `scaleX(${shownTarget})`;
  scene.setProgress(shownTarget);
  cancelAnimationFrame(shownRaf);
  const tick = () => {
    shown += (shownTarget - shown) * 0.08;
    $("#pct").textContent = Math.round(shown * 100);
    if (Math.abs(shownTarget - shown) > 0.004) shownRaf = requestAnimationFrame(tick);
  };
  tick();
}

// ---------------------------------------------------------------- studio: the result ----
let spectro = null;
function finishClone(r, quiet = false) {
  r.audio_url = remote(r.audio_url);
  state.result = r; state.busy = false; root.classList.remove("is-cloning");
  if (!quiet) scene.flash();
  refreshMode();
  $("#result").hidden = false;
  const band = r.band;
  if (viz) viz.drawGauge({ fill: $("#gFill"), ticks: $("#gTicks"), num: $("#gNum"), band: $("#gBand") }, r.similarity, band, state.config.scale);
  else { $("#gNum").textContent = r.similarity.toFixed(2); $("#gBand").textContent = `${band} match`; }
  $("#gScale").textContent = `For scale: two different people score about ${state.config.scale.different.toFixed(2)}, and a real recording scores about ${state.config.scale.same.toFixed(2)} against its own speaker. One clip can vary between runs, so read this as a guide.`;
  $("#durRef").textContent = fmt(r.reference.seconds); $("#durClone").textContent = fmt(r.clone.seconds);
  const facts = [
    `Spoken in ${r.seconds} s on ${r.device === "cuda" ? "the GPU" : "the CPU"}.`,
    r.reference.f0_median && r.clone.f0_median ? `Median pitch: reference ${Math.round(r.reference.f0_median)} Hz, clone ${Math.round(r.clone.f0_median)} Hz.` : null,
    r.consent_similarity != null ? `Spoken consent verified (voice similarity ${r.consent_similarity.toFixed(2)}).` : "Consent: box ticked, no spoken check.",
    "Watermarked and tagged as AI-generated.",
  ].filter(Boolean);
  $("#facts").innerHTML = facts.map((f) => `<li>${f}</li>`).join("");
  $("#download").href = r.audio_url;
  state.clonePeaks = null; drawPeaks($("#cloneWave"), null);
  peaksOf(r.audio_url, 260).then(({ peaks }) => { state.clonePeaks = peaks; drawPeaks($("#cloneWave"), peaks, EMBER, 0); }).catch(() => {});
  $("#flatRefMeta").textContent = fmt(r.reference.seconds); $("#flatCloneMeta").textContent = fmt(r.clone.seconds);
  $("#playRef").disabled = !state.ref; $("#playRef").style.opacity = state.ref ? "" : 0.4;
  const show = () => {
    drawSpectro();
    if (quiet) return;
    $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
    setTimeout(() => play(r.audio_url, "clone", $("#playClone"), cloneTime), 900);
  };
  requestAnimationFrame(show);
  setTimeout(() => { if (!spectro && $("#flat").hidden) show(); }, 400);     // frames are paused in a background tab
}

// After a reload, bring back the last clone of this browser tab (clones are kept for an hour).
async function restoreLast() {
  let last;
  try { last = JSON.parse(sessionStorage.getItem("lastClone")); } catch { return; }
  if (!last?.job) return;
  try {
    const job = await api(`/web/api/jobs/${last.job}`);
    if (job.status !== "done") return;
    const s = state.config.samples.find((x) => x.id === last.sample);
    if (s) await setReference({ sample: s.id, url: s.url, name: `${s.id.toUpperCase()} · CMU ARCTIC` });
    finishClone(job.result, true);
  } catch { sessionStorage.removeItem("lastClone"); }
}
function cloneTime(p) { if (state.clonePeaks) drawPeaks($("#cloneWave"), state.clonePeaks, EMBER, p); }
function drawSpectro() {
  const r = state.result; if (!r || !viz) return;
  const a = viz.decodeAnalysis(r.reference), b = viz.decodeAnalysis(r.clone);
  const flat = $(".seg .is-active").dataset.view === "flat";
  $("#flat").hidden = !flat; $("#spectro3d").hidden = flat;
  $("#spectroNote").textContent = flat
    ? "Time runs left to right, pitch rises bottom to top, brightness is loudness. The white line is the pitch of the voice."
    : "Drag to turn. Time runs left to right, pitch rises front to back, height is loudness. The white line is the pitch of the voice.";
  if (flat) { viz.drawHeat($("#heatRef"), a, "ice"); viz.drawHeat($("#heatClone"), b, "ember"); return; }
  try {
    spectro ||= new viz.Spectro3D($("#spectro3d"));
    spectro.build(a, b);
    window.voiceSpectro = spectro;
  } catch (e) {
    console.warn("3D spectrogram unavailable:", e);
    $$(".seg button").forEach((x) => x.classList.toggle("is-active", x.dataset.view === "flat"));
    drawSpectro();
  }
}

// ---------------------------------------------------------------- spoken consent ----
function resetSpoken() {
  $("#phraseBox").hidden = true; $("#phraseRec").hidden = true; $("#phraseState").textContent = "";
  $("#phraseBtn").textContent = "Get a phrase"; $("#phraseRec").textContent = "Record the speaker";
}

// ---------------------------------------------------------------- wiring ----
function wireStudio() {
  $$("#steps button").forEach((b) => b.addEventListener("click", () => !state.busy && goStep(+b.dataset.step)));
  $("#back").addEventListener("click", () => goStep(state.step - 1));
  $("#next").addEventListener("click", () => {
    const problem = stepValid(state.step);
    if (problem) { showError(problem); return; }
    state.step < 2 ? goStep(state.step + 1) : startClone();
  });
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => {
    $$(".tabs button").forEach((x) => x.classList.toggle("is-active", x === b));
    $$(".tabpane").forEach((p) => p.classList.toggle("is-active", p.dataset.tabpane === b.dataset.tab));
  }));

  // example voices
  $("#voices").innerHTML = state.config.samples.map((s, i) => `<button type="button" class="voice" data-id="${s.id}" data-url="${s.url}" style="--a:${i * 90}deg"><span class="avatar">${s.id}</span><span><b>${s.id.toUpperCase()}</b><span>${s.label}</span></span><span class="eq" aria-hidden="true"><i></i><i></i><i></i><i></i></span></button>`).join("")
    || `<p class="fine">No example voices are installed. Record or upload a sample instead.</p>`;
  $$(".voice").forEach((v) => v.addEventListener("click", async () => {
    await setReference({ sample: v.dataset.id, url: v.dataset.url, name: `${v.dataset.id.toUpperCase()} · CMU ARCTIC` });
    play(v.dataset.url, "ref", $("#refPlay"), refTime);
  }));
  $("#refPlay").addEventListener("click", () => state.ref && play(state.ref.url, "ref", $("#refPlay"), refTime));

  // record
  const recordSample = () => toggleRecording($("#recBtn"), $("#recLabel"), 15, ({ blob, seconds }) => {
    $("#recLabel").textContent = "Press to record again. Stops by itself at 15 seconds.";
    if (seconds < 3) { showError(`That was ${fmt(seconds)}. Record at least 3 seconds of speech.`); return; }
    setReference({ blob, name: "Your recording", fileName: "recording.wav", recorded: true });
  }, $("#recCancel"), () => { $("#recLabel").textContent = "Take discarded. Press to record again."; });
  $("#recBtn").addEventListener("click", recordSample);
  $("#recCancel").addEventListener("click", () => state.recording?.cancel());
  $("#refRemove").addEventListener("click", clearReference);
  $("#refRedo").addEventListener("click", () => {
    clearReference();
    $$(".tabs button").forEach((x) => x.classList.toggle("is-active", x.dataset.tab === "record"));
    $$(".tabpane").forEach((p) => p.classList.toggle("is-active", p.dataset.tabpane === "record"));
    recordSample();
  });

  // expressiveness
  const expr = $("#expr");
  const showExpr = () => {
    const v = +expr.value;
    $("#exprName").textContent = v < 0.4 ? "Calm" : v <= 0.6 ? "Natural" : v < 0.85 ? "Lively" : "Dramatic";
    expr.style.setProperty("--fill", `${((v - 0.25) / 0.75) * 100}%`);
  };
  expr.addEventListener("input", showExpr); showExpr();

  // upload (click or drop)
  const takeFile = (file) => {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) { showError("That file is larger than 20 MB. Choose a shorter clip."); return; }
    setReference({ blob: file, name: file.name, fileName: file.name });
  };
  $("#refFile").addEventListener("change", (e) => takeFile(e.target.files[0]));
  dropZone($("#refDrop"), takeFile);

  // words
  const text = $("#text"), count = $("#count");
  text.maxLength = state.config.max_text_chars; $("#maxChars").textContent = state.config.max_text_chars;
  const recount = () => { count.textContent = text.value.length; showError(""); };
  text.addEventListener("input", recount);
  $$("#chips button").forEach((c) => c.addEventListener("click", () => { text.value = c.textContent; recount(); text.focus(); }));
  text.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#next").click(); });

  // consent
  $("#consent").addEventListener("change", () => showError(""));
  if (state.config.require_spoken_consent) { $("#spoken").open = true; $("#spokenTag").textContent = "required"; }
  $("#phraseBtn").addEventListener("click", async () => {
    try {
      const c = await api("/web/api/consent", { method: "POST" });
      state.challenge = c.challenge_id; state.consentBlob = null;
      $("#phrase").textContent = c.phrase; $("#phraseBox").hidden = false; $("#phraseRec").hidden = false;
      $("#phraseBtn").textContent = "Get another phrase"; $("#phraseState").textContent = `Valid for ${Math.round(c.expires_in_s / 60)} minutes.`;
    } catch (e) { showError(e.message); }
  });
  $("#phraseCancel").addEventListener("click", () => state.recording?.cancel());
  $("#phraseRec").addEventListener("click", () => toggleRecording($("#phraseRec"), $("#phraseState"), 20, ({ blob, seconds }) => {
    state.consentBlob = blob; $("#phraseRec").textContent = "Record again";
    $("#phraseState").textContent = `Recorded ${fmt(seconds)}. It is checked when you clone.`;
  }, $("#phraseCancel"), () => { $("#phraseState").textContent = "Discarded. Record again when ready."; }));

  // result
  $("#playRef").addEventListener("click", () => state.ref && play(state.ref.url, "ref", $("#playRef"), null));
  $("#playClone").addEventListener("click", () => state.result && play(state.result.audio_url, "clone", $("#playClone"), cloneTime));
  $("#again").addEventListener("click", () => {
    stopPlayback(); state.result = null; $("#result").hidden = true; sessionStorage.removeItem("lastClone"); refreshMode(); goStep(1);
    $("#studio").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  $$(".seg button").forEach((b) => b.addEventListener("click", () => {
    $$(".seg button").forEach((x) => x.classList.toggle("is-active", x === b)); drawSpectro();
  }));

  liveWave($("#liveWave"), () => state.recording?.analyser || playing?.analyser || null, () => (playing?.which === "clone" ? EMBER : ICE));
}

function dropZone(zone, onFile) {
  ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("is-over"); }));
  zone.addEventListener("drop", (e) => onFile(e.dataTransfer.files[0]));
}

function wireEvidence() {
  $("#pairs").innerHTML = state.config.pairs.map((p) => `<div class="pair"><b>${p.id}</b><button type="button" data-kind="real" data-url="${p.real}"><i class="dot ice"></i>Real</button><button type="button" data-kind="clone" data-url="${p.clone}"><i class="dot ember"></i>Clone</button></div>`).join("")
    || `<p class="fine">Example clips are not installed on this server.</p>`;
  $$(".pair button").forEach((b) => b.addEventListener("click", () => {
    const starting = !(playing && playing.btn === b);
    play(b.dataset.url, b.dataset.kind === "real" ? "ref" : "clone", b, null);
    state.pairPlaying = starting; refreshMode();
  }));
}

function markShowcase() {
  // A visible note in the studio and the detector, so visitors know why nothing is cloned here.
  for (const sel of ["#console", ".detector"]) {
    const box = $(sel); if (!box) continue;
    const note = document.createElement("p");
    note.className = "showcase-note";
    note.innerHTML = `<b>Showcase</b><span>${SHOWCASE_NOTE}</span>`;
    box.prepend(note);
  }
}

function wireDetector() {
  const box = $(".detector");
  const check = async (file) => {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) { toast("That file is larger than 20 MB."); return; }
    box.classList.add("is-busy"); $("#detResult").hidden = true;
    const form = new FormData(); form.append("file", file, file.name);
    try {
      const r = await api("/web/api/detect", { method: "POST", body: form });
      const v = $("#detVerdict");
      v.className = `det-verdict ${r.watermarked ? "is-found" : "is-clean"}`;
      v.textContent = r.watermarked ? "AI watermark found" : "No watermark found";
      $("#detDetail").textContent = r.watermarked
        ? (r.studio_id_matches ? "This audio was made by this studio: the ID in the watermark matches." : "The audio carries an AudioSeal watermark, but its ID is not this studio's.")
        : "This is a real recording, audio from another tool, or a clone whose watermark was damaged.";
      $("#detBar").style.transform = `scaleX(${r.confidence})`;
      $("#detMeta").textContent = `${file.name} · detector confidence ${r.confidence.toFixed(2)}${r.metadata_comment ? ` · file tag: ${r.metadata_comment}` : ""}`;
      $("#detResult").hidden = false; scene.flash();
    } catch (e) { toast(e.message); } finally { box.classList.remove("is-busy"); $("#detFile").value = ""; }
  };
  $("#detFile").addEventListener("change", (e) => check(e.target.files[0]));
  dropZone($("#detDrop"), check);
}

// Numbers that count up when they come into view: <span data-count="78" data-dec="0">78</span>
const pendingCounts = [];
function countUp(el) {
  const target = +el.dataset.count, dec = +(el.dataset.dec || 0);
  const show = (v) => { el.textContent = dec ? v.toFixed(dec) : Math.round(v).toLocaleString("en-US"); };
  const start = performance.now(), dur = 1700; let done = false;
  const step = (now) => {
    if (done) return;
    const k = Math.max(0, Math.min(1, (now - start) / dur)); show(target * (1 - Math.pow(1 - k, 4)));
    if (k < 1) requestAnimationFrame(step);
  };
  show(0); requestAnimationFrame(step);
  setTimeout(() => { done = true; show(target); }, dur + 150);          // also when frames are paused
}

function wirePage() {
  const fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  $$("#headline .word").forEach((w, i) => w.style.setProperty("--i", i));

  // headings rise word by word
  $$("h2").forEach((h) => {
    const words = h.textContent.trim().split(/\s+/);
    h.setAttribute("aria-label", words.join(" "));
    h.innerHTML = words.map((w, i) => `<span class="w" aria-hidden="true"><span style="--i:${i}">${w}</span></span>`).join(" ");
  });

  const io = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (!en.isIntersecting) return;
    en.target.classList.add("is-in"); io.unobserve(en.target);
    if (!calm) $$("[data-count]", en.target).forEach((c) => (root.classList.contains("ready") ? countUp(c) : pendingCounts.push(c)));
  }), { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
  $$(".reveal").forEach((el) => {
    const sibs = [...el.parentElement.children].filter((c) => c.classList.contains("reveal"));
    el.style.setProperty("--d", `${sibs.indexOf(el) * 90}ms`); io.observe(el);
  });

  // pointer: a light inside glass panes, a soft spotlight on the page, cards that lean, buttons that follow
  const spot = $("#spot");
  document.addEventListener("pointermove", (e) => {
    if (fine) { spot.style.setProperty("--sx", `${e.clientX}px`); spot.style.setProperty("--sy", `${e.clientY}px`); spot.classList.add("is-on"); }
    const g = e.target.closest?.(".glass"); if (!g) return;
    const r = g.getBoundingClientRect();
    g.style.setProperty("--mx", `${e.clientX - r.left}px`); g.style.setProperty("--my", `${e.clientY - r.top}px`);
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", () => spot.classList.remove("is-on"));
  if (fine && !calm) {
    $$(".tilt").forEach((el) => {
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect(), px = (e.clientX - r.left) / r.width - 0.5, py = (e.clientY - r.top) / r.height - 0.5;
        el.classList.add("is-tilting");
        el.style.setProperty("--ry", `${(px * 9).toFixed(2)}deg`); el.style.setProperty("--rx", `${(-py * 9).toFixed(2)}deg`);
      });
      el.addEventListener("pointerleave", () => { el.classList.remove("is-tilting"); el.style.setProperty("--rx", "0deg"); el.style.setProperty("--ry", "0deg"); });
    });
    $$(".btn-primary, .nav-cta, .btn-listen").forEach((el) => {
      el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        el.style.setProperty("--tx", `${((e.clientX - r.left - r.width / 2) * 0.22).toFixed(1)}px`); el.style.setProperty("--ty", `${((e.clientY - r.top - r.height / 2) * 0.32).toFixed(1)}px`);
      });
      el.addEventListener("pointerleave", () => { el.style.setProperty("--tx", "0px"); el.style.setProperty("--ty", "0px"); });
    });
  }

  // navigation: the pill follows the pointer; the rail and the small-screen menu are built from the sections
  const links = $("#navLinks");
  $$("a", links).forEach((a) => a.addEventListener("pointerenter", () => movePill(a)));
  links.addEventListener("pointerleave", () => movePill());
  $("#rail").innerHTML = $$("main > section").map((sec) => `<a href="#${sec.id}"><span>${sec.dataset.name}</span><i></i></a>`).join("");
  const menu = $("#menu"), menuBtn = $("#menuBtn");
  const setMenu = (open) => {
    root.classList.toggle("menu-open", open); menu.inert = !open;
    menuBtn.setAttribute("aria-expanded", open); menuBtn.setAttribute("aria-label", open ? "Close the menu" : "Open the menu");
  };
  menuBtn.addEventListener("click", () => setMenu(!root.classList.contains("menu-open")));
  $$("a", menu).forEach((a) => a.addEventListener("click", () => setMenu(false)));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMenu(false); });

  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", () => { updateLayout(); movePill(); });
  onScroll();
  $$(".rail a").forEach((a) => a.classList.toggle("is-current", a.getAttribute("href") === `#${currentSection}`));
}

// ---------------------------------------------------------------- colour themes ----
function setTheme(name) {
  const t = applyTheme(name, { scene, viz });
  ICE = t.a; EMBER = t.b;
  $$("#themes button").forEach((b) => b.classList.toggle("is-current", b.dataset.theme === name));
  $("#themeName").textContent = t.label;
  if (state.ref?.peaks) drawPeaks($("#refWave"), state.ref.peaks, ICE, 0);
  if (state.clonePeaks) drawPeaks($("#cloneWave"), state.clonePeaks, EMBER, 0);
  if (state.result) drawSpectro();
}
function wireThemes() {
  const box = $("#themes");
  for (const [id, t] of Object.entries(THEMES)) {
    const b = document.createElement("button");
    b.type = "button"; b.dataset.theme = id; b.title = `${t.label}: ${t.note}`; b.setAttribute("aria-label", `${t.label} theme: ${t.note}`);
    b.style.setProperty("--c1", t.a); b.style.setProperty("--c2", t.b); b.style.setProperty("--c0", t.bg);
    b.addEventListener("click", () => setTheme(id));
    box.append(b);
  }
}

async function boot() {
  wirePage(); wireThemes();
  applyTheme(currentTheme());                                   // page colours at once; the stage follows when it is ready
  const stage = bootStage();
  try {
    state.config = await api("/web/api/config");
    for (const s of state.config.samples) s.url = remote(s.url);
    for (const p of state.config.pairs) { p.real = remote(p.real); p.clone = remote(p.clone); }
  } catch (e) { toast(e.message); }
  if (state.config.license_url) $("#licenseLink").href = state.config.license_url;
  wireStudio(); wireEvidence(); wireDetector(); wireHeroPlay();
  if (SHOWCASE) markShowcase();
  await stage;
  setTheme(currentTheme());
  await restoreLast();
  refreshMode(); updateLayout();
}
boot();
