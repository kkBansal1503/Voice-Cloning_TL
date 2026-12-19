// Result visuals: the two Mel-spectrograms as 3D ridgeline landscapes (Three.js), the same
// data as flat heatmaps with the pitch track, and the similarity gauge.
import * as THREE from "three";

const LINES = { ice: 0x7fe3ff, ember: 0xff8a4c };
/** Replace the two colour ramps and the frame-line colours (used by the colour themes). */
export function setPalettes(ramps, lines) { Object.assign(PALETTES, ramps); for (const k in lines) LINES[k] = new THREE.Color(lines[k]).getHex(); }
const PALETTES = {
  ice: [[0, [2, 4, 12]], [0.3, [10, 40, 110]], [0.6, [30, 130, 235]], [0.82, [127, 227, 255]], [1, [240, 252, 255]]],
  ember: [[0, [10, 3, 2]], [0.3, [110, 18, 10]], [0.6, [235, 70, 30]], [0.82, [255, 150, 80]], [1, [255, 240, 205]]],
};
function colourAt(name, v) {
  const p = PALETTES[name];
  for (let i = 1; i < p.length; i++) if (v <= p[i][0]) {
    const [a, ca] = p[i - 1], [b, cb] = p[i], t = (v - a) / (b - a);
    return [ca[0] + (cb[0] - ca[0]) * t, ca[1] + (cb[1] - ca[1]) * t, ca[2] + (cb[2] - ca[2]) * t];
  }
  return p[p.length - 1][1];
}

/** base64 bytes -> { data: Uint8Array (band-major), bands, frames, f0, ... } */
export function decodeAnalysis(a) {
  const bin = atob(a.mel), data = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
  return { ...a, data };
}

// Mel band (0..bands) of a frequency in Hz, Slaney scale as used by librosa, top at 8 kHz.
function melBand(hz, bands) {
  const mel = (f) => (f < 1000 ? f / (200 / 3) : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27));
  return (mel(hz) / mel(8000)) * bands;
}

/** Flat heatmap with the pitch track drawn on top. */
export function drawHeat(canvas, a, palette) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = +canvas.getAttribute("height");
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d");
  const img = new ImageData(a.frames, a.bands);
  for (let b = 0; b < a.bands; b++) for (let f = 0; f < a.frames; f++) {
    const c = colourAt(palette, Math.pow(a.data[b * a.frames + f] / 255, 1.25)), o = ((a.bands - 1 - b) * a.frames + f) * 4;
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  const off = document.createElement("canvas"); off.width = a.frames; off.height = a.bands;
  off.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = true; g.drawImage(off, 0, 0, canvas.width, canvas.height);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.lineWidth = 1.8; g.strokeStyle = "#fff"; g.shadowColor = "#fff"; g.shadowBlur = 6; g.lineJoin = "round";
  let pen = false; g.beginPath();
  a.f0.forEach((hz, i) => {
    if (hz == null) { pen = false; return; }
    const x = ((i + 0.5) / a.frames) * w, y = h - (melBand(hz, a.bands) / a.bands) * h;
    pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true;
  });
  g.stroke();
}

/** Two spectrograms as ridgeline terrains. Drag to turn. */
export class Spectro3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
    this.pivot = new THREE.Group(); this.scene.add(this.pivot);
    this.yaw = -0.5; this.pitch = 0.52; this.dist = 10.2; this.auto = true; this.grow = 0; this.raf = 0;
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; this.auto = false; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.yaw += (e.clientX - drag.x) * 0.006; this.pitch = Math.max(0.12, Math.min(1.35, this.pitch + (e.clientY - drag.y) * 0.005));
      drag = { x: e.clientX, y: e.clientY };
    });
    const end = () => { drag = null; };
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("wheel", (e) => { if (!e.ctrlKey) return; e.preventDefault(); this.dist = Math.max(7, Math.min(16, this.dist + e.deltaY * 0.01)); }, { passive: false });
    this.resize = this.resize.bind(this); window.addEventListener("resize", this.resize);
  }

  terrain(a, palette, z0) {
    const rows = 40, W = 8.4, D = 2.7, H = 2.5, cols = a.frames, group = new THREE.Group();
    const level = (r, c) => { const b = r * 2; return (a.data[b * cols + c] + a.data[(b + 1) * cols + c]) / 510; };
    const pos = new Float32Array(rows * (cols - 1) * 6), col = new Float32Array(rows * (cols - 1) * 6), base = new Float32Array(rows * (cols - 1) * 2);
    let o = 0, q = 0;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols - 1; c++) for (let k = 0; k < 2; k++) {
      const cc = c + k, v = Math.pow(level(r, cc), 1.7), rgb = colourAt(palette, Math.min(1, v * 0.85 + 0.14));
      pos[o] = (cc / (cols - 1) - 0.5) * W; pos[o + 1] = v * H; pos[o + 2] = z0 + (0.5 - r / (rows - 1)) * D;
      col[o] = rgb[0] / 255; col[o + 1] = rgb[1] / 255; col[o + 2] = rgb[2] / 255;
      base[q++] = v * H; o += 3;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.62, blending: THREE.AdditiveBlending, depthWrite: false }));
    lines.userData.base = base; group.add(lines);
    // the pitch track, floating just above the ridges
    const pts = [];
    a.f0.forEach((hz, i) => {
      if (hz == null || i >= cols - 1 || a.f0[i + 1] == null) return;
      for (const j of [i, i + 1]) {
        const band = melBand(a.f0[j], a.bands), r = Math.min(rows - 1, Math.max(0, Math.round(band / 2)));
        pts.push((j / (cols - 1) - 0.5) * W, Math.pow(level(r, j), 1.7) * H + 0.07, z0 + (0.5 - band / 2 / (rows - 1)) * D);
      }
    });
    const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
    const pitchLine = new THREE.LineSegments(pg, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95 }));
    pitchLine.userData.base = Float32Array.from(pts.filter((_, i) => i % 3 === 1)); group.add(pitchLine);
    // a faint floor frame
    const frame = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-W / 2, 0, z0 - D / 2), new THREE.Vector3(W / 2, 0, z0 - D / 2), new THREE.Vector3(W / 2, 0, z0 + D / 2), new THREE.Vector3(-W / 2, 0, z0 + D / 2),
    ]), new THREE.LineBasicMaterial({ color: LINES[palette], transparent: true, opacity: 0.35 }));
    group.add(frame);
    return group;
  }

  build(reference, clone) {
    this.pivot.clear();
    this.pivot.add(this.terrain(reference, "ice", -1.75), this.terrain(clone, "ember", 1.75));
    this.pivot.position.y = -0.55;
    this.grow = 0; this.auto = true; this.resize();
    cancelAnimationFrame(this.raf);
    const tick = () => {
      this.raf = requestAnimationFrame(tick);
      if (!this.canvas.isConnected || this.canvas.offsetParent === null) return;
      this.step();
    };
    tick();
  }

  /** Step the animation by hand (frames do not run while the page is in the background). */
  advance(frames) { for (let i = 0; i < frames; i++) this.step(); }

  step() {
    {
      if (this.grow < 1) {                                   // ridges rise from the floor
        this.grow = Math.min(1, this.grow + 0.014);
        const e = 1 - Math.pow(1 - this.grow, 3);
        this.pivot.traverse((m) => {
          const b = m.userData.base; if (!b) return;
          const p = m.geometry.attributes.position.array;
          for (let i = 0; i < b.length; i++) p[i * 3 + 1] = b[i] * e;
          m.geometry.attributes.position.needsUpdate = true;
        });
      }
      if (this.auto) this.yaw = -0.5 + Math.sin(performance.now() / 4200) * 0.32;
      const cp = Math.cos(this.pitch), dist = this.dist * Math.max(1, 1.7 / this.camera.aspect);   // a narrow canvas needs more distance
      this.camera.position.set(Math.sin(this.yaw) * cp * dist, Math.sin(this.pitch) * dist, Math.cos(this.yaw) * cp * dist);
      this.camera.lookAt(0, 0, 0);
      this.renderer.render(this.scene, this.camera);
    }
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
}

/** Similarity gauge: arc from 0 to 1 with the two reference points of the scale. */
export function drawGauge({ fill, ticks, num, band }, value, bandName, scale) {
  const R = 100, cx = 120, cy = 130, len = Math.PI * R;
  const at = (v, r) => { const a = Math.PI * (1 - v); return [cx + Math.cos(a) * r, cy - Math.sin(a) * r]; };
  ticks.innerHTML = [scale.different, scale.same].map((v) => {
    const [x1, y1] = at(v, R - 11), [x2, y2] = at(v, R + 11), [tx, ty] = at(v, R + 23);
    return `<g class="g-tick"><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/><text x="${tx}" y="${ty + 3}" text-anchor="middle">${v.toFixed(2)}</text></g>`;
  }).join("");
  fill.style.strokeDasharray = len; fill.style.strokeDashoffset = len;
  requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.strokeDashoffset = len * (1 - Math.max(0, Math.min(1, value))); }));
  band.textContent = `${bandName} match`;
  const start = performance.now();
  let finished = false;
  const step = (now) => {
    if (finished) return;
    const k = Math.min(1, (now - start) / 1700), e = 1 - Math.pow(1 - k, 3);
    num.textContent = (value * e).toFixed(2);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  setTimeout(() => { finished = true; num.textContent = value.toFixed(2); fill.style.strokeDashoffset = len * (1 - Math.max(0, Math.min(1, value))); }, 1900);   // also when frames are paused
}
