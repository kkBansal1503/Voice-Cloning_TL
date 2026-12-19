// Colour themes. Each one names the two voice colours (first = the reference voice, second = the clone),
// the page background, and the colours of the 3D stage (neb = the three nebula colours, lum = how bright the nebula is). applyTheme() sets the CSS variables on <html>
// and hands the stage and the spectrogram their colours.
export const THEMES = {
  graphite2: {
    label: "Graphite", note: "Silver and lime on black, with a grid floor",
    a: "#f4f4f2", aDeep: "#a3a39f", aLight: "#ffffff", b: "#c8ff4d", bDeep: "#74c80a", bLight: "#f0ffc8",
    ink: "#050505", bg: "#060606", neb: ["#5c5c59", "#30302f", "#74c80a"], lum: 0.34, panel: ["33, 33, 33", "12, 12, 12"], panelAlpha: 0.72, onA: "#0c0c0c",
    orb: ["#8e8e8a", "#ffffff", "#63b800", "#eaffb0"], grid: 0.32, dust: "#e6e6e0",
  },
  aurora: {
    label: "Aurora", note: "Mint green and violet on deep teal",
    a: "#6ff5c2", aDeep: "#10b981", aLight: "#d9fff1", b: "#c79bff", bDeep: "#8b4dff", bLight: "#eedfff",
    ink: "#03080a", bg: "#04131a", neb: ["#10b981", "#1e7bd0", "#8b4dff"], lum: 0.62, panel: ["24, 58, 62", "10, 28, 34"], onA: "#03170f",
  },
  orchid: {
    label: "Orchid", note: "Periwinkle and pink on indigo",
    a: "#a9b8ff", aDeep: "#5b6dff", aLight: "#e3e8ff", b: "#ff7ad9", bDeep: "#e0329f", bLight: "#ffd8f4",
    ink: "#06051a", bg: "#0b0920", neb: ["#4f5bff", "#7a3fe0", "#e0329f"], lum: 0.55, panel: ["46, 42, 96", "22, 18, 52"], onA: "#0a0d2a",
  },
};

const DEFAULT = "graphite2";   // used until the reader picks one

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const mixRgb = (x, y, t) => x.map((v, i) => Math.round(v + (y[i] - v) * t));

/** Five-stop ramp for a spectrogram: black, dark, deep, accent, light. */
function ramp(deep, accent, light) {
  const d = rgb(deep), dark = mixRgb([0, 0, 0], d, 0.42), black = mixRgb([0, 0, 0], d, 0.05);
  return [[0, black], [0.3, dark], [0.6, d], [0.82, rgb(accent)], [1, rgb(light)]];
}

export function currentTheme() {
  const asked = new URLSearchParams(location.search).get("theme");
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch { /* private mode */ }
  return THEMES[asked] ? asked : THEMES[saved] ? saved : DEFAULT;
}

export function applyTheme(name, { scene, viz } = {}) {
  if (!THEMES[name]) name = DEFAULT;
  const t = THEMES[name], s = document.documentElement.style;
  document.documentElement.dataset.theme = name;
  const set = { "--ice": t.a, "--ice-deep": t.aDeep, "--ice-light": t.aLight, "--ice-rgb": rgb(t.a).join(", "),
    "--ember": t.b, "--ember-deep": t.bDeep, "--ember-light": t.bLight, "--ember-rgb": rgb(t.b).join(", "),
    "--ink": t.ink, "--on-ice": t.onA,
    "--panel": `linear-gradient(180deg, rgba(${t.panel[0]}, ${t.panelAlpha ?? 0.5}), rgba(${t.panel[1]}, ${(t.panelAlpha ?? 0.5) + 0.02}))`, "--panel-flat": `rgba(${t.panel[1]}, ${(t.panelAlpha ?? 0.5) + 0.05})` };
  for (const k in set) s.setProperty(k, set[k]);
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", t.ink);
  scene?.setPalette?.({ bg: t.bg, a: t.neb[0], mid: t.neb[1], b: t.neb[2], lum: t.lum, grid: t.grid ?? 0, dust: t.dust ?? "#8cb8ff",
    refA: t.orb?.[0] ?? t.aDeep, refB: t.orb?.[1] ?? t.aLight, cloneA: t.orb?.[2] ?? t.bDeep, cloneB: t.orb?.[3] ?? t.bLight, accentA: t.a, accentB: t.b });
  viz?.setPalettes?.({ ice: ramp(t.aDeep, t.a, t.aLight), ember: ramp(t.bDeep, t.b, t.bLight) }, { ice: t.a, ember: t.b });
  try { localStorage.setItem("theme", name); } catch { /* private mode */ }
  return t;
}
