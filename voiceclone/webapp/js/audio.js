// Audio helpers: one shared AudioContext, a microphone recorder that produces WAV files
// (the server reads WAV, MP3, FLAC and OGG, not the WebM a MediaRecorder gives), analysers
// for the 3D stage, and waveform drawing.

let ctx = null;
export function audioContext() {
  if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}

const WORKLET = `
class Tap extends AudioWorkletProcessor {
  process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; }
}
registerProcessor("tap", Tap);`;
let workletReady = null;

function encodeWav(chunks, sampleRate) {
  const n = chunks.reduce((s, c) => s + c.length, 0);
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (let i = 0; i < c.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, c[i]));
    v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

/** Start recording the microphone. Returns { analyser, stop() -> Promise<{blob, seconds}> }. */
export async function record() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot record audio. Upload a file instead.");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  } catch {
    throw new Error("The microphone is blocked. Allow microphone access for this page, or upload a file instead.");
  }
  const ac = audioContext();
  if (!workletReady) workletReady = ac.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" })));
  await workletReady;
  const source = ac.createMediaStreamSource(stream);
  const analyser = ac.createAnalyser(); analyser.fftSize = 1024; analyser.smoothingTimeConstant = 0.6;
  const tap = new AudioWorkletNode(ac, "tap");
  const chunks = [];
  tap.port.onmessage = (e) => chunks.push(e.data);
  source.connect(analyser); source.connect(tap);
  return {
    analyser,
    stop() {
      source.disconnect(); tap.port.onmessage = null; tap.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const samples = chunks.reduce((s, c) => s + c.length, 0);
      return { blob: encodeWav(chunks, ac.sampleRate), seconds: samples / ac.sampleRate };
    },
  };
}

/** An analyser fed by an <audio> element (made once per element). */
const tapped = new WeakMap();
export function analyserFor(el) {
  if (!tapped.has(el)) {
    const ac = audioContext();
    const analyser = ac.createAnalyser(); analyser.fftSize = 1024; analyser.smoothingTimeConstant = 0.72;
    ac.createMediaElementSource(el).connect(analyser); analyser.connect(ac.destination);
    tapped.set(el, analyser);
  }
  audioContext();
  return tapped.get(el);
}

/** Decode a Blob or URL and return { peaks: Float32Array(bins), seconds }. */
export async function peaksOf(src, bins = 220) {
  const data = src instanceof Blob ? await src.arrayBuffer() : await (await fetch(src)).arrayBuffer();
  const buf = await audioContext().decodeAudioData(data);
  const ch = buf.getChannelData(0), step = Math.max(1, Math.floor(ch.length / bins)), peaks = new Float32Array(bins);
  let top = 0;
  for (let b = 0; b < bins; b++) {
    let m = 0;
    for (let i = b * step, e = Math.min(ch.length, i + step); i < e; i++) m = Math.max(m, Math.abs(ch[i]));
    peaks[b] = m; top = Math.max(top, m);
  }
  if (top > 0) for (let b = 0; b < bins; b++) peaks[b] /= top;
  return { peaks, seconds: buf.duration };
}

function fit(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight || +canvas.getAttribute("height");
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { g, w, h };
}

/** Draw a bar waveform; bars before `progress` (0..1) are lit in `color`. */
export function drawPeaks(canvas, peaks, color, progress = 0) {
  const { g, w, h } = fit(canvas);
  g.clearRect(0, 0, w, h);
  if (!peaks) return;
  const bars = Math.max(24, Math.floor(w / 4)), bw = w / bars;
  for (let i = 0; i < bars; i++) {
    const p = peaks[Math.floor((i / bars) * peaks.length)] || 0, bh = Math.max(2, p * (h - 4));
    g.fillStyle = i / bars < progress ? color : "rgba(190,215,255,0.28)";
    g.beginPath(); g.roundRect(i * bw + 0.8, (h - bh) / 2, Math.max(1.2, bw - 1.6), bh, 1.5); g.fill();
  }
}

/** Draw the live signal of an analyser as a glowing line. Returns a stop function. */
export function liveWave(canvas, getAnalyser, getColor) {
  let raf = 0, data = null;
  const loop = () => {
    raf = requestAnimationFrame(loop);
    const { g, w, h } = fit(canvas), an = getAnalyser();
    g.clearRect(0, 0, w, h);
    if (!an) return;
    if (!data || data.length !== an.fftSize) data = new Uint8Array(an.fftSize);
    an.getByteTimeDomainData(data);
    const color = getColor();
    g.lineWidth = 2; g.strokeStyle = color; g.shadowColor = color; g.shadowBlur = 14; g.lineJoin = "round";
    g.beginPath();
    for (let i = 0, n = 256; i < n; i++) {
      const x = (i / (n - 1)) * w, y = h / 2 + ((data[Math.floor((i / n) * data.length)] - 128) / 128) * (h / 2 - 4) * 1.6;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
  };
  loop();
  return () => cancelAnimationFrame(raf);
}
