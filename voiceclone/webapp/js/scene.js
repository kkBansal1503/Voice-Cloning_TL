// The 3D stage behind the page.
//   - two "voice orbs" made of particles: ice = the reference voice, ember = the clone. Each is shaped by
//     the sound it is fed (microphone, a playing clip) through eight frequency bands; in silence it breathes.
//   - around them: orbiting motes, a drifting nebula, a floor of points that ripples with the sound,
//     a stream of particles from the reference to the clone while a clone is made, and a shockwave when it is done.
//   - on top: bloom, a slight colour fringe towards the edges, and film grain.
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";

const BANDS = 8;

// Simplex noise by Ian McEwan and Stefan Gustavson (Ashima Arts), MIT licence.
const NOISE = /* glsl */ `
vec3 mod289(vec3 x){return x-floor(x*(1./289.))*289.;} vec4 mod289(vec4 x){return x-floor(x*(1./289.))*289.;}
vec4 permute(vec4 x){return mod289(((x*34.)+1.)*x);} vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-.85373472095314*r;}
float snoise(vec3 v){const vec2 C=vec2(1./6.,1./3.);const vec4 D=vec4(0.,.5,1.,2.);
vec3 i=floor(v+dot(v,C.yyy));vec3 x0=v-i+dot(i,C.xxx);vec3 g=step(x0.yzx,x0.xyz);vec3 l=1.-g;vec3 i1=min(g.xyz,l.zxy);vec3 i2=max(g.xyz,l.zxy);
vec3 x1=x0-i1+C.xxx;vec3 x2=x0-i2+C.yyy;vec3 x3=x0-D.yyy;i=mod289(i);
vec4 p=permute(permute(permute(i.z+vec4(0.,i1.z,i2.z,1.))+i.y+vec4(0.,i1.y,i2.y,1.))+i.x+vec4(0.,i1.x,i2.x,1.));
float n_=.142857142857;vec3 ns=n_*D.wyz-D.xzx;vec4 j=p-49.*floor(p*ns.z*ns.z);vec4 x_=floor(j*ns.z);vec4 y_=floor(j-7.*x_);
vec4 x=x_*ns.x+ns.yyyy;vec4 y=y_*ns.x+ns.yyyy;vec4 h=1.-abs(x)-abs(y);vec4 b0=vec4(x.xy,y.xy);vec4 b1=vec4(x.zw,y.zw);
vec4 s0=floor(b0)*2.+1.;vec4 s1=floor(b1)*2.+1.;vec4 sh=-step(h,vec4(0.));vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy;vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
vec3 p0=vec3(a0.xy,h.x);vec3 p1=vec3(a0.zw,h.y);vec3 p2=vec3(a1.xy,h.z);vec3 p3=vec3(a1.zw,h.w);
vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));p0*=norm.x;p1*=norm.y;p2*=norm.z;p3*=norm.w;
vec4 m=max(.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.);m=m*m;
return 42.*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));}
`;

const POINT_VERT = /* glsl */ `
uniform float uTime, uTurb, uSize, uPixel, uForm, uAmp;
uniform float uBands[${BANDS}];
attribute float aSeed;
varying float vLift; varying float vFace; varying float vSeed;
${NOISE}
void main(){
  vec3 dir = normalize(position);
  float n1 = snoise(dir * 1.35 + vec3(0., uTime * .11, uTime * .07));
  float n2 = snoise(dir * 3.4 - vec3(uTime * .19));
  float lat = clamp(dir.y * .5 + .5, 0., .999) * float(${BANDS - 1});
  int i0 = int(floor(lat));
  float band = mix(uBands[i0], uBands[min(i0 + 1, ${BANDS - 1})], fract(lat));
  float ripple = .55 + .45 * sin(atan(dir.z, dir.x) * 5. + lat * 2.2 + uTime * 1.6 + n1 * 2.5);
  float lift = (n1 * .2 + n2 * .06) * uTurb + band * ripple * .62 + uAmp * .07;
  float shell = mix(.8, 1., pow(aSeed, .28));
  vec3 p = dir * (1. + lift) * shell;
  vec3 far = dir * (2.6 + 5. * aSeed) + vec3(sin(aSeed * 91. + uTime * .31), cos(aSeed * 73. + uTime * .23), sin(aSeed * 57. - uTime * .19)) * .7;
  float form = smoothstep(0., 1., clamp(uForm * 1.7 - aSeed * .7, 0., 1.));
  p = mix(far, p, form);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uSize * uPixel * (.55 + aSeed * .95) * (1. + band * .9) * mix(.7, 1., form) / -mv.z;
  vLift = lift; vSeed = aSeed;
  vFace = normalize(normalMatrix * dir).z;
}`;

const POINT_FRAG = /* glsl */ `
uniform vec3 uColA, uColB; uniform float uOpacity, uTime;
varying float vLift; varying float vFace; varying float vSeed;
void main(){
  vec2 c = gl_PointCoord - .5; float d = length(c);
  float soft = smoothstep(.5, .05, d);
  vec3 col = mix(uColA, uColB, smoothstep(-.12, .42, vLift));
  col = mix(col, vec3(1.), smoothstep(.55, 1.1, vLift) * .45);
  float twinkle = .8 + .2 * sin(uTime * (1.5 + vSeed * 3.) + vSeed * 60.);
  float a = soft * uOpacity * twinkle * mix(.3, 1., smoothstep(-.6, .7, vFace)) * (.6 + vSeed * .6);
  gl_FragColor = vec4(col * a, a);
}`;

const CORE_VERT = /* glsl */ `varying vec3 vN; varying vec3 vV;
void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`;
const CORE_FRAG = /* glsl */ `uniform vec3 uCol; uniform vec3 uColDeep; uniform float uOpacity; varying vec3 vN; varying vec3 vV;
void main(){ float f = pow(1. - max(dot(vN, vV), 0.), 3.2); vec3 c = mix(uColDeep, uCol, f); float a = (f * 1.25 + .05) * uOpacity; gl_FragColor = vec4(c * a, a); }`;

// Motes on three tilted orbits around an orb. aOrb = (phase, radius, tilt, speed).
const MOTE_VERT = /* glsl */ `
uniform float uTime, uPixel, uAmp; attribute vec4 aOrb; varying float vA;
void main(){
  float a = aOrb.x * 6.2831853 + uTime * (.22 + aOrb.w * .4);
  float r = aOrb.y * (1. + uAmp * .4);
  vec3 p = vec3(cos(a) * r, 0., sin(a) * r);
  float cx = cos(aOrb.z), sx = sin(aOrb.z); p = vec3(p.x, -p.z * sx, p.z * cx);
  float cz = cos(aOrb.z * 1.7 + .4), sz = sin(aOrb.z * 1.7 + .4); p = vec3(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uPixel * (5. + 13. * fract(aOrb.x * 7.31)) / -mv.z;
  vA = .3 + .7 * fract(aOrb.x * 13.7);
}`;
const DOT_FRAG = /* glsl */ `uniform vec3 uCol; uniform float uOpacity; varying float vA;
void main(){ float d = length(gl_PointCoord - .5); float a = smoothstep(.5, 0., d); a *= a * uOpacity * vA; gl_FragColor = vec4(uCol, a); }`;

// The nebula: a full-screen layer of slow, folded noise. uWarm moves it from ice to ember; uFocus is where the orbs are.
const NEBULA_VERT = /* glsl */ `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 1., 1.); }`;
const NEBULA_FRAG = /* glsl */ `
uniform float uTime, uAspect, uWarm, uEnergy, uScroll; uniform vec2 uFocus; uniform vec3 uDeep, uA, uMid, uB; varying vec2 vUv;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }   // no sin: exact on every GPU
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y); }
float fbm(vec2 p){ float a = .5, s = 0.; for (int i = 0; i < 4; i++){ s += a * vnoise(p); p = p * 2.03 + vec2(17., 9.); a *= .5; } return s; }
void main(){
  vec2 p = (vUv - .5) * vec2(uAspect, 1.);
  vec2 w = p + vec2(0., uScroll * .35);
  float t = uTime * .028;
  vec2 q = vec2(fbm(w * 1.25 + vec2(t, -t * .7)), fbm(w * 1.25 + vec2(-t * .8, t) + 4.));
  float n = fbm(w * 1.5 + q * 1.9 + vec2(0., t * .5));
  float m = fbm(w * 1.1 - q * 1.6 + 9. + vec2(t * .6, 0.));
  vec2 d = p - uFocus; float glow = exp(-dot(d, d) * 2.2);
  vec3 ice = uA, teal = uMid, ember = uB, deep = uDeep;
  // a base that is lighter towards the top, like a sky, so the page never sits on flat black
  vec3 col = deep + (ice * .06 + deep * .5) * smoothstep(-.7, .7, p.y);
  // with a clone present, blue keeps the reference side and orange takes the clone side, so the two do not mix to grey
  float side = smoothstep(-.55, .55, d.x);
  col += ice * smoothstep(.44, .86, n) * (.62 + .8 * glow) * mix(1., 1.25 - 1.05 * side, uWarm);
  col += teal * smoothstep(.52, .92, fbm(w * .9 + q + 21.)) * (.5 - uWarm * .4);
  col += ember * smoothstep(.44, .88, m) * (.10 + 1.1 * uWarm * (.25 + side));
  // two slow ribbons of light that cross the view
  float r1 = (w.y - .16 - .22 * (fbm(vec2(w.x * .7 + t * 1.6, t)) - .5)) * 3.2;
  float r2 = (w.y + .30 - .26 * (fbm(vec2(w.x * .6 - t * 1.3, t + 7.)) - .5)) * 2.6;
  col += mix(ice * .7, mix(ice * .7, ember * .7, side), uWarm) * exp(-r1 * r1) * (.4 + .6 * n);
  col += mix(teal * .7, mix(teal * .7, ember * .5, side), uWarm) * exp(-r2 * r2) * (.3 + .6 * m);
  col += mix(ice, mix(ice, ember, side), uWarm) * glow * (.38 + uEnergy * 1.4);
  col *= 1. - .4 * smoothstep(.32, 1.12, length(p * vec2(.78, 1.)));
  gl_FragColor = vec4(col, 1.);
}`;

// The floor: a grid of points that carries slow swells and a ripple spreading from under the orbs.
const FLOOR_VERT = /* glsl */ `
uniform float uTime, uPixel, uEnergy, uOpacity; uniform vec2 uFocus; varying float vA; varying float vH;
void main(){
  vec3 p = position; float r = distance(p.xz, uFocus);
  float swell = sin(p.x * .55 + uTime * .5) * .10 + sin(p.z * .45 - uTime * .7) * .12;
  float rip = sin(r * 2.4 - uTime * 2.2) * exp(-r * .2) * (.10 + uEnergy * 1.2);
  p.y += swell + rip; vH = rip;
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uPixel * (24. + max(rip, 0.) * 90.) / -mv.z;
  float fade = smoothstep(27., 7., -mv.z) * smoothstep(15., 8., abs(p.x));
  vA = fade * uOpacity * (.3 + .7 * smoothstep(-.04, .12, rip));
}`;
const FLOOR_FRAG = /* glsl */ `uniform vec3 uColA, uColB; uniform float uWarm; varying float vA; varying float vH;
void main(){ float d = length(gl_PointCoord - .5); float a = smoothstep(.5, .1, d) * vA;
  vec3 col = mix(mix(uColA, uColB, uWarm), vec3(1.), smoothstep(.04, .3, vH) * .7); gl_FragColor = vec4(col, a); }`;

// Thin lines over the floor points (only some themes show them); they ride the same swells and ripple.
const GRID_VERT = /* glsl */ `
uniform float uTime, uEnergy, uOpacity; uniform vec2 uFocus; varying float vA; varying float vH;
void main(){
  vec3 p = position; float r = distance(p.xz, uFocus);
  float swell = sin(p.x * .55 + uTime * .5) * .10 + sin(p.z * .45 - uTime * .7) * .12;
  float rip = sin(r * 2.4 - uTime * 2.2) * exp(-r * .2) * (.10 + uEnergy * 1.2);
  p.y += swell + rip; vH = rip;
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  vA = smoothstep(26., 6., -mv.z) * smoothstep(15., 7., abs(p.x)) * uOpacity * (.45 + .55 * smoothstep(-.04, .14, rip));
}`;
const GRID_FRAG = /* glsl */ `uniform vec3 uColA, uColB; uniform float uWarm; varying float vA; varying float vH;
void main(){ vec3 col = mix(uColA, uColB, clamp(uWarm + smoothstep(.03, .2, vH) * .8, 0., 1.)); gl_FragColor = vec4(col, vA); }`;

// The stream from the reference orb to the clone while a clone is being made.
const STREAM_VERT = /* glsl */ `
uniform float uTime, uPixel, uFlow; uniform vec3 uFrom, uTo; attribute vec4 aR; varying float vA; varying float vT;
void main(){
  float t = fract(aR.w + uTime * (.10 + .14 * aR.x));
  float arc = sin(t * 3.14159265);
  vec3 p = mix(uFrom, uTo, t);
  p.y += arc * (.35 + .75 * aR.y) * (aR.z > .5 ? 1. : -1.);
  p.z += arc * (aR.z - .5) * 1.8;
  p += (aR.xyz - .5) * .16 * (1. + arc);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uPixel * (7. + 16. * aR.x) / -mv.z;
  vA = arc * uFlow * (.35 + .65 * aR.y); vT = t;
}`;
const STREAM_FRAG = /* glsl */ `uniform vec3 uColA, uColB; varying float vA; varying float vT;
void main(){ float d = length(gl_PointCoord - .5); float a = smoothstep(.5, 0., d); a *= a * vA;
  gl_FragColor = vec4(mix(uColA, uColB, smoothstep(.25, .8, vT)), a); }`;

// Far dust with depth: small sharp points and a few large soft ones, each twinkling at its own pace.
const DUST_VERT = /* glsl */ `
uniform float uTime, uPixel, uWarmDots; uniform vec3 uTint; attribute float aS; varying float vA; varying vec3 vC;
void main(){
  vec4 mv = modelViewMatrix * vec4(position, 1.);
  gl_Position = projectionMatrix * mv;
  float big = aS * aS * aS;
  gl_PointSize = uPixel * (34. + 190. * big * big) / -mv.z;
  float tw = sin(uTime * (.5 + aS * 2.2) + aS * 50.); tw = .4 + .6 * tw * tw;
  vA = tw * mix(.95, .2, big) * smoothstep(34., 12., -mv.z);
  vC = mix(uTint, vec3(1., .72, .5), step(.84, fract(aS * 9.7)) * uWarmDots);
}`;
const DUST_FRAG = /* glsl */ `varying float vA; varying vec3 vC;
void main(){ float d = length(gl_PointCoord - .5); float a = smoothstep(.5, 0., d); gl_FragColor = vec4(vC, a * a * vA); }`;

// Last pass: colour fringe that grows towards the edges (and with a flash), plus film grain.
const FinishShader = {
  uniforms: { tDiffuse: { value: null }, uTime: { value: 0 }, uFringe: { value: 0.01 } },
  vertexShader: /* glsl */ `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
  fragmentShader: /* glsl */ `uniform sampler2D tDiffuse; uniform float uTime, uFringe; varying vec2 vUv;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main(){
  vec2 d = vUv - .5; vec2 off = d * dot(d, d) * uFringe;
  vec3 c = vec3(texture2D(tDiffuse, vUv + off).r, texture2D(tDiffuse, vUv).g, texture2D(tDiffuse, vUv - off).b);
  float g = hash(vUv * vec2(1733., 977.) + fract(uTime) * 61.) - .5;
  c += g * (.0035 + .035 * c);
  gl_FragColor = vec4(max(c, 0.), 1.);
}`,
};

function softDot() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"), grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(0.25, "rgba(255,255,255,.42)"); grad.addColorStop(0.6, "rgba(255,255,255,.08)"); grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function fibonacciSphere(n) {
  const pos = new Float32Array(n * 3), seed = new Float32Array(n), g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), t = g * i;
    pos[i * 3] = Math.cos(t) * r; pos[i * 3 + 1] = y; pos[i * 3 + 2] = Math.sin(t) * r;
    seed[i] = Math.random();
  }
  return { pos, seed };
}

class Voice {
  constructor(count, colA, colB, pixel, glowMap) {
    this.group = new THREE.Group();
    const { pos, seed } = fibonacciSphere(count);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 9);
    this.uniforms = {
      uTime: { value: 0 }, uTurb: { value: 1 }, uSize: { value: 13 }, uPixel: { value: pixel }, uForm: { value: 0 },
      uAmp: { value: 0 }, uOpacity: { value: 0 }, uBands: { value: new Float32Array(BANDS) },
      uColA: { value: new THREE.Color(colA) }, uColB: { value: new THREE.Color(colB) },
    };
    this.points = new THREE.Points(geo, new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: POINT_VERT, fragmentShader: POINT_FRAG,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.coreUniforms = { uCol: { value: new THREE.Color(colB) }, uColDeep: { value: new THREE.Color(colA) }, uOpacity: { value: 0 } };
    this.core = new THREE.Mesh(new THREE.SphereGeometry(0.97, 48, 48), new THREE.ShaderMaterial({
      uniforms: this.coreUniforms, vertexShader: CORE_VERT, fragmentShader: CORE_FRAG,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    // three thin rings that carry the live waveform
    this.rings = [];
    for (let k = 0; k < 3; k++) {
      const n = 256, g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      const ring = new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: colB, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
      ring.rotation.set(Math.PI / 2 + (k - 1) * 0.5, k * 0.9, 0);
      ring.userData = { radius: 1.36 + k * 0.16, n };
      this.rings.push(ring); this.group.add(ring);
    }
    // a soft halo behind the orb, and motes on three orbits around it
    this.halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowMap, color: colA, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }));
    this.halo.scale.setScalar(5.4); this.halo.position.z = -0.4;
    const motes = 720, orb = new Float32Array(motes * 4);
    for (let i = 0; i < motes; i++) {
      const lane = i % 3;
      orb[i * 4] = Math.random(); orb[i * 4 + 1] = 1.5 + lane * 0.27 + (Math.random() - 0.5) * 0.07;
      orb[i * 4 + 2] = 0.45 + lane * 0.85 + (Math.random() - 0.5) * 0.05; orb[i * 4 + 3] = (lane % 2 ? -1 : 1) * (0.5 + Math.random() * 0.5);
    }
    const mg = new THREE.BufferGeometry();
    mg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(motes * 3), 3));
    mg.setAttribute("aOrb", new THREE.BufferAttribute(orb, 4));
    mg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 4);
    this.moteUniforms = { uTime: { value: 0 }, uPixel: { value: pixel }, uAmp: { value: 0 }, uOpacity: { value: 0 }, uCol: { value: new THREE.Color(colB) } };
    this.motes = new THREE.Points(mg, new THREE.ShaderMaterial({ uniforms: this.moteUniforms, vertexShader: MOTE_VERT, fragmentShader: DOT_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    this.group.add(this.halo, this.points, this.core, this.motes);
    this.cur = { x: 0, y: 0, z: 0, scale: 1, form: 0, opacity: 0, turb: 1 };
    this.target = { ...this.cur };
    this.bands = new Float32Array(BANDS);
    this.analyser = null; this.freq = null; this.wave = null; this.amp = 0;
  }

  setColors(deep, light) {
    this.uniforms.uColA.value.set(deep); this.uniforms.uColB.value.set(light);
    this.coreUniforms.uColDeep.value.set(deep); this.coreUniforms.uCol.value.set(light);
    this.halo.material.color.set(deep); this.moteUniforms.uCol.value.set(light);
    this.rings.forEach((r) => r.material.color.set(light));
  }

  feed(analyser) {
    this.analyser = analyser;
    if (!analyser) { this.wave = null; return; }
    { this.freq = new Uint8Array(analyser.frequencyBinCount); this.wave = new Uint8Array(analyser.fftSize); }
  }

  update(t, dt, dim = 1) {
    const c = this.cur, g = this.target, k = 1 - Math.exp(-dt * 3.2);
    for (const key in c) c[key] += (g[key] - c[key]) * k;
    let energy = 0;
    if (this.analyser) {
      this.analyser.getByteFrequencyData(this.freq);
      this.analyser.getByteTimeDomainData(this.wave);
      // eight bands, spaced so speech (100 Hz to 6 kHz) fills them
      const edges = [2, 5, 9, 15, 24, 38, 60, 96, 150], n = this.freq.length;
      for (let b = 0; b < BANDS; b++) {
        let s = 0, lo = Math.min(edges[b], n - 1), hi = Math.min(edges[b + 1], n);
        for (let i = lo; i < hi; i++) s += this.freq[i];
        const v = Math.pow(s / Math.max(1, hi - lo) / 255, 1.5) * (1 + b * 0.22);
        this.bands[b] += (v - this.bands[b]) * (v > this.bands[b] ? 0.55 : 0.12);
        energy += this.bands[b];
      }
      energy /= BANDS;
    } else {
      for (let b = 0; b < BANDS; b++) {
        const v = 0.055 + 0.05 * Math.sin(t * 0.9 + b * 0.8) * Math.sin(t * 0.37 + b);
        this.bands[b] += (v - this.bands[b]) * 0.05;
      }
    }
    this.amp += (energy - this.amp) * 0.2;
    const u = this.uniforms;
    u.uTime.value = t; u.uForm.value = c.form; u.uOpacity.value = c.opacity * dim; u.uTurb.value = c.turb; u.uAmp.value = this.amp;
    u.uBands.value.set(this.bands);
    this.coreUniforms.uOpacity.value = c.opacity * c.form * dim * (0.5 + this.amp * 0.9);
    this.halo.material.opacity = c.opacity * c.form * dim * (0.2 + this.amp * 0.5);
    this.halo.scale.setScalar(5.4 * (1 + this.amp * 0.5));
    const mu = this.moteUniforms; mu.uTime.value = t; mu.uAmp.value = this.amp; mu.uOpacity.value = c.opacity * c.form * dim * 0.85;
    this.group.position.set(c.x, c.y, c.z);
    this.group.scale.setScalar(Math.max(0.0001, c.scale));
    this.points.rotation.y = t * 0.07; this.points.rotation.x = Math.sin(t * 0.13) * 0.18;
    this.rings.forEach((ring, k) => {
      const { radius, n } = ring.userData, p = ring.geometry.attributes.position.array;
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2;
        const w = this.wave ? (this.wave[(i * 4) % this.wave.length] - 128) / 128 : Math.sin(a * 9 + t * (1.5 + k)) * 0.02;
        const r = radius + w * 0.38 * (this.analyser ? 1 : 0.6);
        p[i * 3] = Math.cos(a) * r; p[i * 3 + 1] = Math.sin(a) * r; p[i * 3 + 2] = 0;
      }
      ring.geometry.attributes.position.needsUpdate = true;
      ring.rotation.z = t * (0.05 + k * 0.03) * (k % 2 ? -1 : 1);
      ring.material.opacity = c.opacity * c.form * dim * dim * (0.05 + this.amp * 0.9);
    });
  }
}

export function createScene(canvas) {
  const small = Math.min(window.innerWidth, window.innerHeight) < 700;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
  let pixel = Math.min(window.devicePixelRatio || 1, 1.75);
  renderer.setPixelRatio(pixel);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05060a);   // not setClearColor: a clear colour is not colour-managed in the composer
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 80);
  camera.position.set(0, 0, 9.5);
  const HALF_H = Math.tan(THREE.MathUtils.degToRad(18)) * 9.5;   // half the visible height at z = 0
  const pixelUniforms = [];                                       // every uPixel, so quality changes reach all shaders

  // nebula (drawn first, behind everything)
  const nebulaU = { uTime: { value: 0 }, uAspect: { value: 1 }, uWarm: { value: 0 }, uEnergy: { value: 0 }, uScroll: { value: 0 }, uFocus: { value: new THREE.Vector2() },
    uDeep: { value: new THREE.Color(0.0028, 0.0042, 0.01) }, uA: { value: new THREE.Color(0.01, 0.055, 0.15) }, uMid: { value: new THREE.Color(0.003, 0.075, 0.085) }, uB: { value: new THREE.Color(0.16, 0.042, 0.014) } };
  const nebula = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms: nebulaU, vertexShader: NEBULA_VERT, fragmentShader: NEBULA_FRAG, depthTest: false, depthWrite: false }));
  nebula.frustumCulled = false; nebula.renderOrder = -10; scene.add(nebula);

  // floor of points
  const NX = small ? 90 : 150, NZ = small ? 44 : 70, floorPos = new Float32Array(NX * NZ * 3);
  for (let z = 0, k = 0; z < NZ; z++) for (let x = 0; x < NX; x++, k += 3) {
    floorPos[k] = (x / (NX - 1) - 0.5) * 30; floorPos[k + 1] = -2.75; floorPos[k + 2] = 5 - (z / (NZ - 1)) * 22;
  }
  const floorGeo = new THREE.BufferGeometry(); floorGeo.setAttribute("position", new THREE.BufferAttribute(floorPos, 3));
  const floorU = { uTime: { value: 0 }, uPixel: { value: pixel }, uEnergy: { value: 0 }, uOpacity: { value: 0.5 }, uWarm: { value: 0 }, uFocus: { value: new THREE.Vector2() },
    uColA: { value: new THREE.Color("#3f9dff") }, uColB: { value: new THREE.Color("#ff7a3d") } };
  const floor = new THREE.Points(floorGeo, new THREE.ShaderMaterial({ uniforms: floorU, vertexShader: FLOOR_VERT, fragmentShader: FLOOR_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  floor.frustumCulled = false; scene.add(floor); pixelUniforms.push(floorU.uPixel);

  // grid lines over the floor (opacity 0 unless the theme asks for them)
  const GX = 41, GZ = 23, gridPos = [];
  const gx = (i) => (i / (GX - 1) - 0.5) * 30, gz = (k) => 5 - (k / (GZ - 1)) * 22;
  for (let k = 0; k < GZ; k++) for (let i = 0; i < GX - 1; i++) gridPos.push(gx(i), -2.75, gz(k), gx(i + 1), -2.75, gz(k));
  for (let i = 0; i < GX; i++) for (let k = 0; k < GZ - 1; k++) gridPos.push(gx(i), -2.75, gz(k), gx(i), -2.75, gz(k + 1));
  const gridGeo = new THREE.BufferGeometry(); gridGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(gridPos), 3));
  const gridU = { uTime: floorU.uTime, uEnergy: floorU.uEnergy, uFocus: floorU.uFocus, uWarm: floorU.uWarm, uColA: floorU.uColA, uColB: floorU.uColB, uOpacity: { value: 0 } };
  const grid = new THREE.LineSegments(gridGeo, new THREE.ShaderMaterial({ uniforms: gridU, vertexShader: GRID_VERT, fragmentShader: GRID_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  grid.frustumCulled = false; grid.visible = false; scene.add(grid); let gridLevel = 0;

  // the two voices
  const root = new THREE.Group(); scene.add(root);
  const count = small ? 16000 : 44000, glowMap = softDot();
  const ref = new Voice(count, "#2a78ff", "#aeeeff", pixel, glowMap);
  const clone = new Voice(count, "#ff4320", "#ffc98a", pixel, glowMap);
  root.add(ref.group, clone.group);
  pixelUniforms.push(ref.uniforms.uPixel, clone.uniforms.uPixel, ref.moteUniforms.uPixel, clone.moteUniforms.uPixel);

  // stream from reference to clone
  const streamN = small ? 700 : 1600, streamR = new Float32Array(streamN * 4);
  for (let i = 0; i < streamN * 4; i++) streamR[i] = Math.random();
  const streamGeo = new THREE.BufferGeometry();
  streamGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(streamN * 3), 3));
  streamGeo.setAttribute("aR", new THREE.BufferAttribute(streamR, 4));
  const streamU = { uTime: { value: 0 }, uPixel: { value: pixel }, uFlow: { value: 0 }, uFrom: { value: new THREE.Vector3() }, uTo: { value: new THREE.Vector3() },
    uColA: { value: new THREE.Color("#8fdcff") }, uColB: { value: new THREE.Color("#ff9a5c") } };
  const stream = new THREE.Points(streamGeo, new THREE.ShaderMaterial({ uniforms: streamU, vertexShader: STREAM_VERT, fragmentShader: STREAM_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  stream.frustumCulled = false; root.add(stream); pixelUniforms.push(streamU.uPixel);

  // shockwave when a clone is finished
  const wave = new THREE.Mesh(new THREE.RingGeometry(0.994, 1, 160), new THREE.MeshBasicMaterial({ color: 0xffc08a, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
  root.add(wave); let waveT = 1;

  // far dust, so the space has depth
  const dustN = small ? 800 : 2200, dustPos = new Float32Array(dustN * 3), dustS = new Float32Array(dustN);
  for (let i = 0; i < dustN; i++) {
    const r = 6 + Math.random() * 24, a = Math.random() * Math.PI * 2, b = Math.acos(2 * Math.random() - 1);
    dustPos[i * 3] = r * Math.sin(b) * Math.cos(a); dustPos[i * 3 + 1] = r * Math.cos(b) * 0.7; dustPos[i * 3 + 2] = r * Math.sin(b) * Math.sin(a) - 6;
    dustS[i] = Math.random();
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3)); dustGeo.setAttribute("aS", new THREE.BufferAttribute(dustS, 1));
  const dustU = { uTime: { value: 0 }, uPixel: { value: pixel }, uTint: { value: new THREE.Color(0.55, 0.72, 1) }, uWarmDots: { value: 1 } };
  const dust = new THREE.Points(dustGeo, new THREE.ShaderMaterial({ uniforms: dustU, vertexShader: DUST_VERT, fragmentShader: DUST_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  dust.frustumCulled = false; scene.add(dust); pixelUniforms.push(dustU.uPixel);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.6, 0.26);
  composer.addPass(bloom);
  const finish = new ShaderPass(FinishShader);
  composer.addPass(finish);
  composer.addPass(new OutputPass());

  const state = { mode: "idle", progress: 0, flash: 0, orbit: 0, scroll: 0, flow: 0, warm: 0,
    layout: { x: 0, y: 0, scale: 1, dim: 1, warm: 0 }, layoutCur: { x: 0, y: 0, scale: 1, dim: 1, warm: 0 } };
  const pointer = { x: 0, y: 0, cx: 0, cy: 0 };
  window.addEventListener("pointermove", (e) => { pointer.x = (e.clientX / window.innerWidth) * 2 - 1; pointer.y = (e.clientY / window.innerHeight) * 2 - 1; }, { passive: true });

  function resize() {
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    renderer.setPixelRatio(pixel); composer.setPixelRatio(pixel);
    renderer.setSize(w, h, false); composer.setSize(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    nebulaU.uAspect.value = camera.aspect;
    for (const u of pixelUniforms) u.value = pixel;
  }
  window.addEventListener("resize", resize); resize();

  function applyMode() {
    const p = state.progress, narrow = camera.aspect < 1;
    const gap = narrow ? 0.85 : 1.08;
    if (state.mode === "clone") {
      Object.assign(ref.target, { x: -gap, y: 0, z: 0, scale: 0.78, form: 1, opacity: 1, turb: 1.5 });
      Object.assign(clone.target, { x: gap, y: 0, z: 0, scale: 0.42 + 0.36 * p, form: 0.3 + 0.7 * p, opacity: 0.45 + 0.55 * p, turb: 2.4 - 1.2 * p });
    } else if (state.mode === "result" || state.mode === "pair") {
      Object.assign(ref.target, { x: -gap, y: 0, z: 0, scale: 0.8, form: 1, opacity: 1, turb: 1 });
      Object.assign(clone.target, { x: gap, y: 0, z: 0, scale: 0.8, form: 1, opacity: 1, turb: 1 });
    } else {
      Object.assign(ref.target, { x: 0, y: 0, z: 0, scale: 1.18, form: 1, opacity: 1, turb: state.mode === "listen" ? 1.5 : 1 });
      Object.assign(clone.target, { x: 0, y: 0, z: -1.5, scale: 0.2, form: 0, opacity: 0, turb: 2 });
    }
  }
  applyMode();

  // If the machine cannot keep up, render fewer pixels: it is the cheapest thing to give up.
  const steps = [pixel, 1.25, 1, 0.8].filter((v, i) => i === 0 || v < pixel); let step = 0, slowSum = 0, slowN = 0;
  function watchSpeed(dt) {
    if (dt > 0.2) return;                                   // a pause, not a slow frame
    slowSum += dt; slowN++;
    if (slowN < 80) return;
    const avg = slowSum / slowN; slowSum = 0; slowN = 0;
    if (avg > 0.027 && step < steps.length - 1) { pixel = steps[++step]; resize(); }
  }

  let last = performance.now(), elapsed = 0, raf = 0;
  let first = true, onFirst = null;
  // While a clone is being made the model needs the processor, so the stage draws fewer, smaller frames.
  let busy = false;
  function setBusy(b) {
    if (b === busy) return;
    busy = b;
    const saved = pixel;
    pixel = busy ? Math.min(pixel, 0.75) : steps[step];
    if (pixel !== saved) resize();
  }
  function frame() {
    raf = requestAnimationFrame(frame);
    const now = performance.now();
    if (busy && now - last < 1000 / 24) return;            // about 24 frames a second while cloning
    const real = (now - last) / 1000; last = now;
    if (!busy) watchSpeed(real);
    tick(Math.min(real, 0.05));
  }
  function tick(dt) {
    elapsed += dt;
    const t = elapsed * (reduced ? 0.35 : 1);
    const L = state.layoutCur, T = state.layout, k = 1 - Math.exp(-dt * 2.6);
    for (const key in L) L[key] += (T[key] - L[key]) * k;
    const narrow = camera.aspect < 1;
    root.position.set(narrow ? L.x * 0.15 : L.x, narrow ? L.y + 1.2 : L.y, 0);
    root.scale.setScalar(L.scale * (narrow ? 0.72 : 1));
    pointer.cx += (pointer.x - pointer.cx) * 0.04; pointer.cy += (pointer.y - pointer.cy) * 0.04;
    if (state.mode === "clone") state.orbit += dt * (0.5 + state.progress * 0.5);   // the pair sways while the clone forms
    const turn = state.mode === "clone" ? Math.sin(state.orbit) * 0.5 : pointer.cx * 0.22;
    root.rotation.y += (turn - root.rotation.y) * 0.06;
    root.rotation.x += (pointer.cy * 0.12 - root.rotation.x) * 0.06;
    ref.update(t, dt, L.dim); clone.update(t + 40, dt, L.dim);
    const energy = ref.amp + clone.amp;

    // warmth: ember comes in with the clone, and with sections that are about it
    const modeWarm = state.mode === "clone" ? 0.25 + 0.5 * state.progress : state.mode === "result" || state.mode === "pair" ? 0.55 : 0;
    state.warm += (Math.max(L.warm, modeWarm) - state.warm) * k;
    nebulaU.uTime.value = t; nebulaU.uWarm.value = state.warm; nebulaU.uEnergy.value = energy; nebulaU.uScroll.value = state.scroll;
    nebulaU.uFocus.value.set(root.position.x / (2 * HALF_H), root.position.y / (2 * HALF_H));
    floorU.uTime.value = t; floorU.uEnergy.value = energy; floorU.uWarm.value = state.warm; floorU.uOpacity.value = 0.34 + 0.4 * L.dim;
    floorU.uFocus.value.set(root.position.x, 0);
    gridU.uOpacity.value = gridLevel * (0.35 + 0.65 * L.dim);

    state.flow += ((state.mode === "clone" ? 1 : 0) - state.flow) * k;
    streamU.uTime.value = t; streamU.uFlow.value = state.flow;
    streamU.uFrom.value.copy(ref.group.position); streamU.uTo.value.copy(clone.group.position);
    stream.visible = state.flow > 0.01;

    if (waveT < 1) {
      waveT = Math.min(1, waveT + dt / 1.5);
      const e = 1 - Math.pow(1 - waveT, 3);
      wave.position.copy(clone.group.position); wave.scale.setScalar(0.7 + e * 4.2);
      wave.material.opacity = Math.pow(1 - waveT, 2) * 0.55;
    }
    wave.visible = waveT < 1;

    if (!reduced) { camera.position.x = pointer.cx * 0.55; camera.position.y = -pointer.cy * 0.35; }
    camera.lookAt(0, 0, 0);
    dustU.uTime.value = t;
    dust.rotation.y = t * 0.012; dust.rotation.x = pointer.cy * 0.03; dust.position.y = state.scroll * 7;
    state.flash *= 0.94;
    bloom.strength = 0.75 + state.flash * 1.8 + energy * 0.3;
    finish.uniforms.uTime.value = t; finish.uniforms.uFringe.value = 0.012 + state.flash * 0.1 + energy * 0.01;
    composer.render();
    if (first) { first = false; onFirst && onFirst(); }
  }
  document.addEventListener("visibilitychange", () => {
    cancelAnimationFrame(raf);
    if (!document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); }
  });
  raf = requestAnimationFrame(frame);

  return {
    onFirstFrame(fn) { if (!first) fn(); else onFirst = fn; },
    setLayout(l) { Object.assign(state.layout, l); },
    setMode(mode) { state.mode = mode; applyMode(); setBusy(mode === "clone"); },
    setProgress(p) { state.progress = Math.max(0, Math.min(1, p)); applyMode(); },
    /** Colours of the whole stage (hex strings): background, the two nebula colours and a third between them, and the orbs. */
    setPalette(c) {
      const lin = (hex, k) => new THREE.Color(hex).multiplyScalar(k);
      const bright = (hex) => { const v = new THREE.Color(hex); return 0.2126 * v.r + 0.7152 * v.g + 0.0722 * v.b; };
      // deep colours differ a lot in brightness (a blue is dark, a gold is light): level them so no theme washes out
      const level = (hex, target) => lin(hex, target / Math.max(0.05, bright(hex)));
      const k = c.lum ?? 1;
      nebulaU.uDeep.value.copy(lin(c.bg, 0.8)); nebulaU.uA.value.copy(level(c.a, 0.047 * k)); nebulaU.uMid.value.copy(level(c.mid, 0.05 * k)); nebulaU.uB.value.copy(level(c.b, 0.052 * k));
      scene.background.set(c.bg);
      ref.setColors(c.refA, c.refB); clone.setColors(c.cloneA, c.cloneB);
      floorU.uColA.value.set(c.accentA).lerp(new THREE.Color(c.refA), 0.5); floorU.uColB.value.set(c.accentB).lerp(new THREE.Color(c.cloneA), 0.5);
      streamU.uColA.value.set(c.accentA); streamU.uColB.value.set(c.accentB);
      wave.material.color.set(c.cloneB);
      if (c.dust) { dustU.uTint.value.set(c.dust).multiplyScalar(1.6); dustU.uWarmDots.value = c.dust === "#8cb8ff" ? 1 : 0; }
      gridLevel = c.grid || 0; grid.visible = gridLevel > 0;
    },
    /** How far down the page the reader is, 0 to 1: the dust and the nebula drift with it. */
    setScroll(v) { state.scroll = v; },
    feed(which, analyser) { (which === "clone" ? clone : ref).feed(analyser); },
    flash() { state.flash = 1; waveT = 0; },
    /** World position (on the z = 0 plane) under a point of the window, for placing the orbs. */
    worldAt(px, py) {
      const halfW = HALF_H * camera.aspect;
      return { x: ((px / window.innerWidth) * 2 - 1) * halfW, y: -((py / window.innerHeight) * 2 - 1) * HALF_H };
    },
    get mode() { return state.mode; },
    /** Step the animation by hand (used when the page is in the background, where frames do not run). */
    advance(seconds) { for (let i = 0, n = Math.round(seconds * 30); i < n; i++) tick(1 / 30); },
  };
}
