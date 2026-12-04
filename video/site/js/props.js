// Cardboard props built from unit meshes. Units are metres; the bench top is y = 0, camera side is +z.
import { boxGeom, cylGeom, planeGeom, sheetGeom, wedgeGeom, latheGeom } from './geom.js';
import { Node } from './node.js';
import { asset } from './glb.js';
import { v3, quat } from './math.js';

export const C = {
  kraft: [0.76, 0.6, 0.4, 1], kraft_dark: [0.58, 0.42, 0.26, 1], white: [0.94, 0.92, 0.86, 1], teal: [0.22, 0.5, 0.5, 1],
  orange: [0.92, 0.52, 0.2, 1], red: [0.78, 0.2, 0.17, 1], gold: [0.88, 0.7, 0.25, 1], ink: [0.1, 0.09, 0.09, 1],
  chip: [0.84, 0.78, 0.64, 1], brass: [0.75, 0.6, 0.28, 1], tape: [0.82, 0.72, 0.5, 1], mat: [0.26, 0.38, 0.33, 1],
  paper: [0.93, 0.88, 0.78, 1], grey: [0.6, 0.6, 0.58, 1],
};
export const col = (c) => (typeof c === 'string' ? C[c] : c);
export const UB = boxGeom(1, 1, 1), UC = cylGeom(1, 1, 24), UBOWL = cylGeom(0.62, 1, 24, 1), UP = planeGeom();
export function rng(seed) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

export const box = (w, h, d, c, x = 0, y = 0, z = 0) => Object.assign(new Node(UB, col(c)).size(w, h, d), { pos: [x, y, z] });
export const cyl = (r, h, c, x = 0, y = 0, z = 0) => Object.assign(new Node(UC, col(c)).size(r, h, r), { pos: [x, y, z] });
export function setRod(n, p0, p1, r) {
  const d = v3.sub(p1, p0), l = v3.len(d) || 1e-6;
  n.pos = v3.lerp(p0, p1, 0.5); n.rot = quat.between([0, 1, 0], v3.mul(d, 1 / l)); n.scale = [r, l, r];
  return n;
}
export const rod = (p0, p1, r, c) => setRod(new Node(UC, col(c)), p0, p1, r);
export const disc = (r, c, x, y, z, axis = 'z') => { const n = cyl(r, r * 0.4, c, x, y, z); if (axis === 'z') n.rot = quat.euler(Math.PI / 2, 0, 0); return n; };

const FONT = {
  marker: '"Space Grotesk","Avenir Next","Helvetica Neue",sans-serif',
  stencil: '"Barlow Condensed","DIN Condensed","Impact","Arial Narrow",sans-serif',
  mono: '"IBM Plex Mono","SF Mono","Courier New",monospace',
  display: '"Space Grotesk","Avenir Next","Helvetica Neue",sans-serif',
};
const cv = (w, h) => Object.assign(document.createElement('canvas'), { width: Math.max(2, Math.ceil(w)), height: Math.max(2, Math.ceil(h)) });
const textCache = new Map();
export function textCanvas(text, { font = 'marker', px = 160, color = '#1c1a17' } = {}) {
  const key = `${text}|${font}|${color}|${px}`;
  if (textCache.has(key)) return textCache.get(key);
  const lines = String(text).split('\n'), probe = cv(8, 8).getContext('2d'), f = `bold ${px}px ${FONT[font]}`;
  probe.font = f;
  const w = Math.max(...lines.map((l) => probe.measureText(l).width)) + px * 0.4, h = lines.length * px * 1.2 + px * 0.2;
  const c = cv(w, h), g = c.getContext('2d');
  g.font = f; g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
  lines.forEach((l, i) => g.fillText(l, w / 2, px * 0.1 + (i + 0.5) * px * 1.2));
  textCache.set(key, c);
  return c;
}
// A textured quad (alpha-blended, lit). `h` is world height; `flat` lays it face-up on a surface.
export function sprite(canvas, h, { mode = 2, flat = false, color = [1, 1, 1, 1] } = {}) {
  const n = new Node(UP, color); n.tex = canvas; n.mode = mode; n.shadow = mode !== 2;
  n.scale = [(h * canvas.width) / canvas.height, h, 1];
  if (flat) n.rot = quat.euler(-Math.PI / 2, 0, 0);
  return n;
}
export const label = (text, size, o = {}) => { const c = textCanvas(text, o); return sprite(c, size * 1.2 * String(text).split('\n').length * 1.25, { flat: o.flat }); };

// Floating Apple-keynote typography overlay (no boxes or side borders; renders crisp over the dark spotlight scene).
// Origin is at left-center so it scales cleanly out from a leader line.
const BRIGHT_ACCENT = { '#2d6a68': '#6ee7d8', '#a8321f': '#ff7b6b', '#b8860b': '#ffd166', '#d47324': '#ff9f43', '#b88952': '#f3c68f', '#8c643c': '#e2b587', '#9e9788': '#e0dbd2' };
export function calloutCard(title, sub = '', { accent = '#2d6a68', badge = '', w = 0.36, h = 0.088, cw = 640 } = {}) {
  const hi = BRIGHT_ACCENT[accent] || '#faf7f0';
  const probe = cv(8, 8).getContext('2d');
  const fTitle = `700 52px ${FONT.display}`, fBadge = `700 34px ${FONT.mono}`, fSub = `500 26px ${FONT.mono}`;
  probe.font = fTitle; const tw = probe.measureText(title).width;
  probe.font = fBadge; const bw = badge ? probe.measureText(badge).width + 38 : 0;
  probe.font = fSub; const subUp = sub ? sub.toUpperCase() : '', sw = subUp ? probe.measureText(subUp).width : 0;
  cw = Math.max(cw, Math.ceil(Math.max(tw + bw, sw) + 64));
  const ch = Math.max(110, Math.round(cw * (h / w))), c = cv(cw, ch), g = c.getContext('2d');
  // Transparent canvas — pure luminous floating typography with soft dark cinematic shadow for contrast.
  g.shadowColor = 'rgba(8, 6, 4, 0.92)'; g.shadowBlur = 18; g.shadowOffsetX = 0; g.shadowOffsetY = 3;
  g.fillStyle = '#faf7f0'; g.textBaseline = 'middle'; g.textAlign = 'left';
  g.font = fTitle;
  const yTitle = sub ? ch * 0.35 : ch * 0.52;
  g.fillText(title, 18, yTitle);
  if (badge) {
    g.font = fBadge; g.fillStyle = hi;
    g.fillText(badge, 18 + tw + 22, yTitle + 2);
  }
  if (sub) {
    g.shadowBlur = 12;
    g.fillStyle = 'rgba(250, 247, 240, 0.82)'; g.font = fSub;
    g.fillText(subUp, 18, ch * 0.76);
  }
  const grp = new Node(); grp.overlay = true;
  const face = new Node(UP, [1, 1, 1, 1]); face.tex = c; face.mode = 2; face.shadow = false;
  face.scale = [w * 1.12, h * 1.12, 1]; face.pos = [w * 0.56, 0, 0.004];
  grp.add(face);
  return grp;
}

export { workshop as bench } from './workshop.js';

// Tower of module floors. `thin` scales floor height; each floor is a Node with .base and .h.
export const FLOORS = [['VISION 0.41B', 0.41, 'white'], ['EMBEDDINGS 0.31B', 0.31, 'kraft_dark'], ['LANGUAGE DECODER 1.41B', 1.41, 'kraft'], ['WORLD MODEL 0.49B', 0.49, 'teal'], ['ACTION HEAD 0.16B', 0.16, 'orange']];
export const floorH = (b, thin = 1) => (0.03 + b * 0.075) * thin;
export function tower({ w = 0.26, d = 0.22, thin = 1, floors = FLOORS, gap = 0.004, labels = true } = {}) {
  const g = new Node(); g.floors = []; let y = 0;
  for (const [name, b, mat] of floors) {
    const h = floorH(b, thin), f = new Node();
    f.name = name; f.b = b; f.base = y; f.h = h; f.pos = [0, y, 0];
    f.add(box(w, h, d, mat, 0, h / 2, 0), box(w + 0.02, 0.004, d + 0.02, 'chip', 0, h + 0.002, 0));
    if (labels) f.add(label(name, Math.min(0.019, 0.5 * h + 0.004), { font: 'stencil', px: 80 }).at(0, h / 2, d / 2 + 0.003));
    g.add(f); g.floors.push(f); y += h + gap;
  }
  g.top = y; return g;
}
export function setThin(t, thin, gap = 0.004) { // re-stack a tower at a new thickness
  let y = 0;
  for (const f of t.floors) {
    const h = floorH(f.b, thin); f.kids[0].scale[1] = h; f.kids[0].pos[1] = h / 2; f.kids[1].pos[1] = h + 0.002;
    if (f.kids[2]) f.kids[2].pos[1] = h / 2;
    f.base = y; f.h = h; f.pos[1] = y; y += h + gap;
  }
  t.top = y;
}

export function shippingBox({ w = 0.32, d = 0.28, h = 0.2, text = '4 GB', sub = 'GPU / THIS SIDE UP', lid = false, cutaway = false } = {}) {
  const g = new Node(), t = 0.006;
  g.add(box(w, t, d, 'kraft_dark', 0, 0.006 + t / 2, 0), box(w, h, t, 'kraft', 0, h / 2, -d / 2));
  for (const s of [-1, 1]) g.add(box(t, h, d, 'kraft', (s * w) / 2, h / 2, 0));
  const flap = (len, hx, hz, rot, sx, sz) => {
    const f = new Node(); f.pos = [hx, h, hz]; f.rot = rot; f.add(box(sx, len, sz, 'kraft', 0, len / 2, 0)); g.add(f); return f;
  };
  g.flaps = [];
  if (lid) g.add(box(w + 0.01, t, d + 0.01, 'kraft', 0, h + t / 2, 0), box(0.05, 0.002, d + 0.02, 'tape', 0, h + t + 0.001, 0));
  else {
    g.flaps.push(flap(0.11, 0, -d / 2, quat.euler(-0.84, 0, 0), w, t), flap(0.09, -w / 2, 0, quat.euler(0, 0, 1.2), t, d), flap(0.09, w / 2, 0, quat.euler(0, 0, -0.6), t, d));
    if (!cutaway) g.flaps.push(flap(0.11, 0, d / 2, quat.euler(1.08, 0, 0), w, t));
  }
  if (!cutaway) {
    g.add(box(w, h, t, 'kraft', 0, h / 2, d / 2));
    if (text) g.add(label(text, Math.min(0.12, h * 0.4), { font: 'stencil' }).at(-0.03, h * 0.45, d / 2 + 0.004));
    if (sub) g.add(label(sub, 0.02, { font: 'stencil' }).at(-0.03, h * 0.16, d / 2 + 0.004));
    g.add(box(0.045, h, 0.002, 'tape', w / 2 - 0.045, h / 2, d / 2 + 0.004));
  } else g.add(box(w, 0.012, t, 'kraft', 0, 0.006, d / 2));
  return g;
}

// Soft radial ambient-occlusion contact shadow disc for grounding tabletop props
let _aoTex = null;
function aoShadowTex() {
  if (_aoTex) return _aoTex;
  const c = cv(128, 128), g = c.getContext('2d');
  const rg = g.createRadialGradient(64, 64, 10, 64, 64, 62);
  rg.addColorStop(0.0, 'rgba(6,12,8,0.58)');
  rg.addColorStop(0.58, 'rgba(6,12,8,0.28)');
  rg.addColorStop(1.0, 'rgba(6,12,8,0)');
  g.fillStyle = rg; g.beginPath(); g.arc(64, 64, 62, 0, Math.PI * 2); g.fill();
  return (_aoTex = c);
}
function contactDisc(r, y) {
  const n = new Node(UP, [1, 1, 1, 1]);
  n.tex = aoShadowTex(); n.mode = 2; n.shadow = false;
  n.pos = [0, y, 0]; n.rot = quat.euler(-Math.PI / 2, 0, 0); n.scale = [r * 2, r * 2, 1];
  return n;
}

// Smooth 56-segment glazed stoneware ceramic bowl (recessed foot ring, curved belly, rolled lip, deep interior cavity)
let _bowlG = null, _bowlRimG = null;
export function bowl(c = 'orange') {
  if (!_bowlG) {
    _bowlG = latheGeom([
      [0.0001, -0.0155], [0.028, -0.0155], [0.031, -0.016], [0.0335, -0.016], [0.035, -0.012],
      [0.041, -0.004], [0.047, 0.006], [0.051, 0.016], [0.053, 0.023],
      [0.052, 0.0255], [0.0495, 0.0255], [0.048, 0.022],
      [0.045, 0.012], [0.039, 0.001], [0.030, -0.007], [0.016, -0.010], [0.0001, -0.0105],
    ], 56);
    _bowlRimG = latheGeom([
      [0.0528, 0.0235], [0.0534, 0.0248], [0.0518, 0.0260], [0.0492, 0.0258], [0.0486, 0.0242],
    ], 56);
  }
  const g = Object.assign(new Node(), { _atomic: 'bowl' });
  const body = new Node(_bowlG, typeof c === 'string' && c === 'orange' ? [0.84, 0.43, 0.16, 1] : col(c));
  body.mat = [0.14, 0.05, 0];
  const rim = new Node(_bowlRimG, [0.94, 0.84, 0.68, 1]);
  rim.mat = [0.20, 0.08, 0]; rim.shadow = false;
  const ao = contactDisc(0.050, -0.0152);
  g.ao = ao;
  g.add(body, rim, ao);
  return g;
}

// Smooth 64-segment bone-china porcelain plate with recessed well, flared wing rim, and brushed-gold gilt pinstripe
let _plateG = null, _plateGoldG = null;
export function plate() {
  if (!_plateG) {
    _plateG = latheGeom([
      [0.0001, -0.003], [0.054, -0.003], [0.058, -0.0038], [0.062, -0.0038], [0.067, -0.001],
      [0.082, 0.0035], [0.098, 0.0095], [0.105, 0.0135], [0.106, 0.0150],
      [0.1035, 0.0155], [0.094, 0.0115], [0.076, 0.0055], [0.064, 0.0032], [0.0001, 0.0028],
    ], 64);
    _plateGoldG = latheGeom([
      [0.068, 0.0040], [0.0725, 0.0050], [0.0725, 0.0054], [0.068, 0.0044],
    ], 64);
  }
  const g = Object.assign(new Node(), { _atomic: 'plate' });
  const body = new Node(_plateG, [0.95, 0.94, 0.91, 1]);
  body.mat = [0.11, 0.04, 0];
  const gilt = new Node(_plateGoldG, [0.80, 0.64, 0.28, 1]);
  gilt.mat = [0.20, 0.88, 0]; gilt.shadow = false;
  g.add(body, gilt, contactDisc(0.092, -0.0032));
  return g;
}

// Joint positions of the two-link arm (base at the origin) reaching so its fingertips sit at `grip`.
export function armPose(grip, holding = true, s = 1) {
  const sh = [0, 0.07 * s, 0], wrist = [grip[0], grip[1] + 0.09 * s, grip[2]], rv = v3.sub(wrist, sh);
  const l1 = 0.25 * s, l2 = 0.22 * s, dist = Math.min(v3.len(rv), l1 + l2 - 1e-3), hl = Math.hypot(rv[0], rv[2]) || 1e-6;
  const lift = Math.acos(Math.max(-1, Math.min(1, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist))));
  const pitch = Math.atan2(rv[1], hl) + lift, k = Math.cos(pitch) * l1 / hl;
  const el = [sh[0] + rv[0] * k, sh[1] + Math.sin(pitch) * l1, sh[2] + rv[2] * k], hand = [wrist[0], wrist[1] - 0.04 * s, wrist[2]];
  const sp = (holding ? 0.03 : 0.022) * s;
  return { sh, el, wrist, hand, tips: [-1, 1].map((d) => [[hand[0], hand[1], hand[2] + d * 0.012 * s], [grip[0], grip[1], grip[2] + d * sp]]) };
}

// Precision porcelain-white, dark anodized titanium & brushed-gold articulated robotics arm (Franka/Kinova industrial craft).
let _armGeo = null;
function getArmGeo() {
  if (_armGeo) return _armGeo;
  const baseFlange = latheGeom([
    [0.088, 0.0], [0.088, 0.010], [0.084, 0.014], [0.068, 0.016], [0.064, 0.026], [0.052, 0.030], [0.0001, 0.030],
  ], 48);
  const baseTurret = latheGeom([
    [0.050, 0.028], [0.050, 0.044], [0.044, 0.056], [0.034, 0.066], [0.0001, 0.066],
  ], 44);
  const goldRing = latheGeom([
    [0.052, 0.026], [0.0535, 0.028], [0.0535, 0.033], [0.052, 0.035],
  ], 48);
  const jointDrum = latheGeom([
    [0.0001, -0.034], [0.022, -0.034], [0.028, -0.030], [0.032, -0.022],
    [0.032, 0.022], [0.028, 0.030], [0.022, 0.034], [0.0001, 0.034],
  ], 40);
  const jointTrim = latheGeom([
    [0.026, -0.0315], [0.029, -0.029], [0.029, -0.025], [0.026, -0.024],
    [0.026, 0.024], [0.029, 0.025], [0.029, 0.029], [0.026, 0.0315],
  ], 40);
  const linkCowling = latheGeom([
    [0.0001, -0.50], [0.96, -0.50], [1.06, -0.44], [1.02, -0.10], [0.90, 0.25], [0.84, 0.45], [0.78, 0.50], [0.0001, 0.50],
  ], 36);
  const linkCollar = latheGeom([
    [1.04, -0.47], [1.10, -0.45], [1.10, -0.37], [1.04, -0.35],
  ], 36);
  const wristHousing = latheGeom([
    [0.0001, -0.036], [0.017, -0.036], [0.020, -0.032], [0.020, 0.004], [0.015, 0.010], [0.0001, 0.010],
  ], 36);
  _armGeo = { baseFlange, baseTurret, goldRing, jointDrum, jointTrim, linkCowling, linkCollar, wristHousing };
  return _armGeo;
}

export function arm(s = 1) {
  const G = getArmGeo();
  const g = new Node();
  const pearl = [0.92, 0.92, 0.90, 1], titDark = [0.15, 0.17, 0.20, 1], titMid = [0.34, 0.37, 0.42, 1], gold = [0.82, 0.65, 0.29, 1];

  // Sculpted precision pedestal base + 8 hex mounting bolts + gold harmonic-drive ring
  const baseGrp = new Node().size(s);
  const flange = new Node(G.baseFlange, titDark); flange.mat = [0.28, 0.82, 0];
  const turret = new Node(G.baseTurret, pearl); turret.mat = [0.22, 0.14, 0];
  const bGold = new Node(G.goldRing, gold); bGold.mat = [0.20, 0.88, 0];
  baseGrp.add(flange, turret, bGold, contactDisc(0.102, 0.0008));
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const bolt = cyl(0.0048, 0.007, titMid, Math.cos(a) * 0.075, 0.0145, Math.sin(a) * 0.075);
    bolt.mat = [0.22, 0.90, 0];
    baseGrp.add(bolt);
  }

  // Precision harmonic-drive joint housings (shoulder & elbow)
  const makeJoint = (sc, led = false) => {
    const j = new Node().size(sc * s);
    const drum = new Node(G.jointDrum, titDark); drum.rot = quat.euler(Math.PI / 2, 0, 0); drum.mat = [0.26, 0.84, 0];
    const trim = new Node(G.jointTrim, gold); trim.rot = quat.euler(Math.PI / 2, 0, 0); trim.mat = [0.20, 0.88, 0];
    const cap = cyl(0.014, 0.071, titMid, 0, 0, 0); cap.rot = quat.euler(Math.PI / 2, 0, 0); cap.mat = [0.22, 0.88, 0];
    j.add(drum, trim, cap);
    if (led) {
      const l = cyl(0.025, 0.004, [0.30, 0.95, 0.72, 1], 0, 0, 0.0325);
      l.rot = quat.euler(Math.PI / 2, 0, 0); l.mat = [0.15, 0.0, 1.4];
      j.add(l);
    }
    return j;
  };
  const j1 = makeJoint(1.0, true), j2 = makeJoint(0.84, false);
  j1.pos = [0, 0.07 * s, 0];

  // Smooth tapered porcelain-white aerospace arm links + dark anodized titanium collars + routed cable harness
  const makeLink = () => {
    const lnk = new Node();
    const cowl = new Node(G.linkCowling, pearl); cowl.mat = [0.22, 0.14, 0];
    const colA = new Node(G.linkCollar, titDark); colA.mat = [0.28, 0.82, 0];
    const colB = new Node(G.linkCollar, gold); colB.pos = [0, 0.34, 0]; colB.scale = [0.84, 0.55, 0.84]; colB.mat = [0.20, 0.88, 0];
    lnk.add(cowl, colA, colB);
    return lnk;
  };
  const upper = makeLink(), fore = makeLink();
  const cable = Object.assign(rod([0, 0, 0], [0, 1, 0], 0.0042 * s, [0.06, 0.07, 0.08, 1]), { mat: [0.45, 0.1, 0] });
  const cable2 = Object.assign(rod([0, 0, 0], [0, 1, 0], 0.0038 * s, [0.06, 0.07, 0.08, 1]), { mat: [0.45, 0.1, 0] });

  // Articulated wide-span parallel-jaw precision gripper (physically clamps the bowl's outer walls at ±0.051 m)
  const hand = new Node().size(s);
  const wBody = new Node(G.wristHousing, titDark); wBody.mat = [0.26, 0.84, 0];
  const wGold = cyl(0.021, 0.005, gold, 0, -0.006, 0); wGold.mat = [0.20, 0.88, 0];
  const wLed = box(0.009, 0.004, 0.003, [0.30, 0.96, 0.72, 1], 0, -0.022, 0.020); wLed.mat = [0.1, 0, 1.6];
  // Machined wide linear actuator bridge + twin chrome guide rods
  const rail = box(0.148, 0.012, 0.024, titDark, 0, -0.041, 0); rail.mat = [0.28, 0.84, 0];
  const railCap = box(0.046, 0.016, 0.028, titMid, 0, -0.041, 0); railCap.mat = [0.22, 0.88, 0];
  const guideF = cyl(0.0026, 0.142, [0.82, 0.84, 0.88, 1], 0, -0.046, 0.008); guideF.rot = quat.euler(0, 0, Math.PI / 2); guideF.mat = [0.12, 0.95, 0];
  const guideB = cyl(0.0026, 0.142, [0.82, 0.84, 0.88, 1], 0, -0.046, -0.008); guideB.rot = quat.euler(0, 0, Math.PI / 2); guideB.mat = [0.12, 0.95, 0];
  const makeJaw = (dir) => {
    const jw = new Node();
    const car = box(0.015, 0.014, 0.026, titMid, 0, -0.044, 0); car.mat = [0.26, 0.86, 0];
    const upperF = box(0.008, 0.024, 0.016, pearl, 0, -0.060, 0); upperF.mat = [0.22, 0.16, 0];
    const knuckle = cyl(0.0055, 0.019, gold, 0, -0.072, 0); knuckle.rot = quat.euler(Math.PI / 2, 0, 0); knuckle.mat = [0.20, 0.88, 0];
    // Contoured lower gripping finger angled subtly inward to match the ceramic bowl's outer wall slope
    const lowerGrp = new Node();
    lowerGrp.pos = [0, -0.072, 0]; lowerGrp.rot = quat.euler(0, 0, -dir * 0.14);
    const lowerF = box(0.007, 0.028, 0.015, pearl, 0, -0.014, 0); lowerF.mat = [0.22, 0.16, 0];
    const pad = box(0.004, 0.024, 0.014, [0.07, 0.08, 0.09, 1], -dir * 0.0042, -0.014, 0); pad.mat = [0.82, 0.0, 0];
    lowerGrp.add(lowerF, pad);
    jw.add(car, upperF, knuckle, lowerGrp);
    return jw;
  };
  const jawL = makeJaw(-1), jawR = makeJaw(1);
  hand.add(wBody, wGold, wLed, rail, railCap, guideF, guideB, jawL, jawR);

  g.add(baseGrp, upper, fore, cable, cable2, j1, j2, hand);
  const yaw = (a, b) => quat.euler(0, Math.atan2(b[2] - a[2], -(b[0] - a[0])), 0);
  g.reach = (grip, holding = true) => {
    const clampAmt = typeof holding === 'number' ? Math.max(0, Math.min(1, holding)) : (holding ? 1 : 0);
    const q = armPose(v3.sub(grip, g.pos), clampAmt > 0.5, s), rot = yaw(q.sh, q.wrist), off = (p, o) => [p[0], p[1] + o * s, p[2]];
    setRod(upper, q.sh, q.el, 0.022 * s);
    setRod(fore, q.el, q.wrist, 0.0175 * s);
    setRod(cable, off(q.sh, 0.028), off(q.el, 0.026), 0.0042 * s);
    setRod(cable2, off(q.el, 0.026), off(q.wrist, 0.014), 0.0038 * s);
    j1.rot = j2.rot = rot; j2.pos = q.el;
    hand.pos = [q.wrist[0], q.wrist[1] - 0.002 * s, q.wrist[2]];
    hand.rot = rot;
    // Smooth continuous jaw travel: 0.072m wide open (clear of 0.053m bowl rim) -> 0.056m flush clamp against outer wall
    const jawX = 0.072 - clampAmt * 0.016;
    jawL.pos = [-jawX, 0, 0];
    jawR.pos = [jawX, 0, 0];
  };
  return g;
}

export function thread(p0, p1, lift = 0.25, n = 14) { // red thread as a chain of thin rods sagging upward
  const g = new Node(); let prev = p0;
  for (let i = 1; i <= n; i++) {
    const t = i / n, p = v3.add(v3.lerp(p0, p1, t), [0, Math.sin(t * Math.PI) * lift, 0]);
    g.add(rod(prev, p, 0.0013, 'red')); prev = p;
  }
  return g;
}

// High-contrast thermal-paper receipt: lines are strings or [left, right]; '-' is a crisp horizontal rule.
export function receiptCanvas(title, lines, { w = 720 } = {}) {
  const lh = 72, h = 230 + lines.length * lh + 170, c = cv(w, h), g = c.getContext('2d');
  // Warm anti-bloom matte thermal paper with subtle edge shading
  const grad = g.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, '#dedbd2'); grad.addColorStop(0.12, '#eceae2'); grad.addColorStop(0.88, '#eceae2'); grad.addColorStop(1, '#dcd9cf');
  g.fillStyle = grad; g.beginPath(); g.moveTo(0, 0); g.lineTo(w, 0); g.lineTo(w, h - 22);
  for (let x = w; x > 0; x -= 24) g.lineTo(x - 12, h - ((x / 24) % 2) * 18 - 4);
  g.closePath(); g.fill();
  // Header title & crisp modern Square-style divider rule
  g.fillStyle = '#0e1114'; g.textBaseline = 'middle'; g.font = `700 58px ${FONT.mono}`; g.textAlign = 'center';
  g.fillText(title, w / 2, 76);
  g.fillStyle = '#181c20'; g.fillRect(42, 134, w - 84, 5);
  lines.forEach((l, i) => {
    const y = 212 + i * lh;
    if (l === '-') { g.fillStyle = '#181c20'; g.fillRect(42, y - 2, w - 84, 4); return; }
    const [a, b] = Array.isArray(l) ? l : [l, ''];
    const isAlert = String(a).includes('OVER') || String(b).includes('+');
    g.fillStyle = isAlert ? '#b91c1c' : '#0e1114';
    g.textAlign = 'left'; g.font = `700 44px ${FONT.mono}`; g.fillText(a, 44, y);
    g.textAlign = 'right'; g.font = `700 48px ${FONT.mono}`; g.fillText(b, w - 44, y);
  });
  // Crisp high-contrast barcode at bottom
  const r = rng(7); g.fillStyle = '#0e1114';
  for (let x = 76; x < w - 76; x += 4 + Math.floor(r() * 9)) g.fillRect(x, h - 142, 2 + Math.floor(r() * 5), 76);
  return c;
}
export const receipt = (title, lines, width = 0.15, curl = 0) => {
  const c = receiptCanvas(title, lines), h = (width * c.height) / c.width, n = new Node(sheetGeom(width, h, curl, 16), [1, 1, 1, 1]);
  n.tex = c; n.mode = 2; n.shadow = false; n.h = h; return n;
};

export function moveCard(i, v, w = 0.075) { // one of the seven action chips
  const c = cv(240, 340), g = c.getContext('2d');
  g.fillStyle = '#b98e5a'; g.fillRect(0, 0, 240, 340); g.fillStyle = '#f3ead6'; g.fillRect(14, 14, 212, 312);
  g.strokeStyle = '#8a5e37'; g.lineWidth = 3; g.setLineDash([8, 6]); g.strokeRect(24, 24, 192, 292); g.setLineDash([]);
  g.fillStyle = '#2b2118'; g.font = `bold 34px ${FONT.stencil}`; g.textAlign = 'center'; g.fillText(`MOVE ${i + 1}`, 120, 64);
  g.save(); g.translate(120, 150); const a = Math.atan2(v[1], v[0]);
  g.rotate(-a); g.fillStyle = '#c4501f'; g.beginPath(); g.moveTo(-50, -14); g.lineTo(20, -14); g.lineTo(20, -34); g.lineTo(62, 0); g.lineTo(20, 34); g.lineTo(20, 14); g.lineTo(-50, 14); g.closePath(); g.fill(); g.restore();
  ['X', 'Y', 'Z'].forEach((l, k) => { const y = 226 + k * 26; g.fillStyle = '#2b2118'; g.font = `bold 20px ${FONT.mono}`; g.textAlign = 'left'; g.fillText(l, 36, y); g.fillStyle = '#d6c7a6'; g.fillRect(60, y - 8, 120, 14); g.fillStyle = '#3a7a78'; g.fillRect(120, y - 8, v[k] * 56, 14); });
  const n = new Node(UB, [1, 1, 1, 1]); n.tex = c; n.mode = 1; n.scale = [w, (w * 340) / 240, 0.004]; return n;
}

export function polaroid(h = 0.14, imgUrl = '') {
  const c = cv(300, 360), g = c.getContext('2d');
  const drawFrame = (img) => {
    g.fillStyle = '#f5f1e6'; g.fillRect(0, 0, 300, 360);
    if (img) {
      const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
      const sc = Math.max(260 / iw, 260 / ih), dw = iw * sc, dh = ih * sc;
      g.save(); g.beginPath(); g.rect(20, 20, 260, 260); g.clip();
      g.drawImage(img, 20 + (260 - dw) / 2, 20 + (260 - dh) / 2, dw, dh);
      g.restore();
    } else {
      g.fillStyle = '#252d30'; g.fillRect(20, 20, 260, 260);
    }
    g.fillStyle = '#2b2118'; g.font = `600 18px ${FONT.mono}`; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('CAMERA FRAME', 150, 320);
    c._dirty = true;
  };
  drawFrame(null);
  if (imgUrl && typeof Image !== 'undefined') {
    const img = new Image(); img.crossOrigin = 'anonymous';
    img.onload = () => drawFrame(img);
    img.src = imgUrl;
  }
  const n = new Node(UB, [1, 1, 1, 1]); n.tex = c; n.mode = 1; n.scale = [h * 300 / 360, h, 0.003]; return n;
}

// Bobby Broccoli documentary evidence sheet: dimmed lines with progressive sweep-highlight on active line(s).
export function docHighlight(header, lines, { w = 0.44, h = 0.30, accent = '#a8321f', cw = 760, ch = 520 } = {}) {
  const hi = BRIGHT_ACCENT[accent] || '#ff7b6b';
  const c = cv(cw, ch), g = c.getContext('2d');
  const n = displayMonitor(w, h, c, { flat: false, stand: false, emissive: 0.25, bezel: 0.012, depth: 0.016 });
  let lastKey = '';
  n.set = (active = -1, sweep = 1) => {
    const sw = Math.max(0, Math.min(1, sweep));
    const acts = Array.isArray(active) ? active : [active];
    const key = `${acts.join(',')}|${Math.round(sw * 40)}`;
    if (key === lastKey) return;
    lastKey = key;
    // Deep charcoal archival card with crisp border
    g.fillStyle = '#181d20'; g.fillRect(0, 0, cw, ch);
    g.strokeStyle = 'rgba(250,247,240,0.16)'; g.lineWidth = 4; g.strokeRect(4, 4, cw - 8, ch - 8);
    // Header bar
    g.fillStyle = hi; g.fillRect(28, 28, 10, 32);
    g.fillStyle = 'rgba(250,247,240,0.72)'; g.font = `700 24px ${FONT.mono}`; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText(header, 52, 45);
    g.fillStyle = 'rgba(250,247,240,0.12)'; g.fillRect(28, 78, cw - 56, 2);
    // Document body lines
    const topY = 122, lh = Math.min(62, Math.floor((ch - 148) / Math.max(1, lines.length)));
    lines.forEach((line, idx) => {
      const y = topY + idx * lh;
      const isAct = acts.includes(idx);
      if (isAct && sw > 0.01) {
        const bw = (cw - 64) * sw;
        g.fillStyle = accent === '#2d6a68' ? 'rgba(110, 231, 216, 0.18)' : 'rgba(255, 123, 107, 0.22)';
        g.fillRect(28, y - lh * 0.42, bw, lh * 0.84);
        g.fillStyle = hi;
        g.fillRect(28, y - lh * 0.42, 6, lh * 0.84);
      }
      g.font = isAct ? `700 27px ${FONT.display}` : `500 25px ${FONT.mono}`;
      g.fillStyle = isAct ? `rgba(250, 247, 240, ${0.32 + 0.68 * sw})` : 'rgba(250, 247, 240, 0.24)';
      g.fillText(line, 46, y);
    });
    c._dirty = true;
  };
  n.set(-1, 0);
  return n;
}

// Self-drawing 3D path across the workbench: segments extend continuously along arc length via set(u).
export function drawPath3D(points, { r = 0.0032, color = 'teal', overlay = false } = {}) {
  const g = new Node();
  if (overlay) g.overlay = true;
  const segs = [], lens = [];
  let total = 0;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i], p1 = points[i + 1], l = v3.len(v3.sub(p1, p0));
    const n = rod(p0, p1, r, color);
    n.visible = false;
    g.add(n);
    segs.push({ n, p0, p1, l0: total, l1: total + l });
    lens.push(l);
    total += l;
  }
  g.set = (u) => {
    const d = Math.max(0, Math.min(1, u)) * total;
    for (const s of segs) {
      const f = Math.max(0, Math.min(1, (d - s.l0) / (s.l1 - s.l0 || 1e-6)));
      if (f <= 0.015) { s.n.visible = false; }
      else { s.n.visible = true; setRod(s.n, s.p0, v3.lerp(s.p0, s.p1, f), r); }
    }
  };
  g.set(0);
  return g;
}

// Sleek Square-Terminal-style sculpted matte-white countertop POS terminal (angled full-bleed touchscreen facing camera, front EMV chip slot, integrated rear thermal receipt slot).
export function posTerminal({ screenTitle = 'VLA-JEPA BILL', line1 = '5.6 GB  VRAM', line2 = '73 ms / STEP', badge = 'OVER < 2 GB LIMIT' } = {}) {
  const g = new Node();
  // Seamless sculpted white wedge profile (CCW in Z-Y): low rounded front nose (+Z) sloping smoothly up to rear printer crest (-Z)
  const shellG = wedgeGeom([
    [-0.112, 0.002],
    [0.115, 0.002],
    [0.136, 0.012],
    [0.140, 0.028],
    [0.130, 0.036],
    [-0.095, 0.128],
    [-0.132, 0.124],
    [-0.138, 0.112],
    [-0.136, 0.016],
  ], 0.194, 0.010);
  const shell = new Node(shellG, [0.92, 0.93, 0.94, 1]);
  shell.mat = [0.28, 0.04, 0];
  g.add(shell);

  // Subtle recessed dark-graphite underside foot pad for grounded studio shadow
  const foot = box(0.168, 0.004, 0.210, [0.18, 0.20, 0.22, 1], 0, 0.002, 0);
  foot.mat = [0.65, 0.05, 0];
  g.add(foot);

  // Front EMV chip-card insertion slot (centered on the low front nose)
  const slotTrim = box(0.106, 0.011, 0.005, [0.76, 0.78, 0.80, 1], 0, 0.020, 0.138);
  slotTrim.mat = [0.32, 0.12, 0];
  const slotGap = box(0.096, 0.005, 0.006, [0.05, 0.06, 0.07, 1], 0, 0.020, 0.139);
  slotGap.mat = [0.55, 0.05, 0];
  g.add(slotTrim, slotGap);

  // Integrated recessed thermal paper exit slot along the top rear crest
  const paperSlot = box(0.142, 0.005, 0.014, [0.07, 0.08, 0.09, 1], 0, 0.126, -0.114);
  paperSlot.mat = [0.55, 0.10, 0];
  g.add(paperSlot);

  // Full-bleed glossy jet-black glass bezel + crisp Square-style touchscreen flush on the sloped front face (+22.2 deg toward camera)
  const slopeAngle = Math.atan2(0.128 - 0.036, 0.130 - (-0.095));
  const deck = new Node();
  deck.pos = [0, (0.036 + 0.128) * 0.5, (0.130 - 0.095) * 0.5];
  deck.rot = quat.euler(slopeAngle, 0, 0);

  const bezel = box(0.164, 0.004, 0.222, [0.04, 0.045, 0.055, 1], 0, 0.001, 0);
  bezel.mat = [0.12, 0.15, 0];
  deck.add(bezel);

  // High-resolution Square-style clean white touchscreen UI
  const scCv = cv(640, 840), gx = scCv.getContext('2d');
  gx.fillStyle = '#f2f3f5'; gx.fillRect(0, 0, 640, 840);
  // Subtle top status bar
  gx.fillStyle = '#e5e7eb'; gx.fillRect(0, 0, 640, 92);
  gx.fillStyle = '#111827'; gx.font = `700 32px ${FONT.mono}`; gx.textAlign = 'center'; gx.textBaseline = 'middle';
  gx.fillText(screenTitle, 320, 48);
  // Iconic Square-style crisp status circle emblem (crimson alert ring)
  gx.strokeStyle = '#c83223'; gx.lineWidth = 10;
  gx.beginPath(); gx.arc(320, 232, 74, 0, Math.PI * 2); gx.stroke();
  gx.fillStyle = '#c83223'; gx.font = `700 84px ${FONT.display}`; gx.fillText('!', 320, 236);
  // Big crisp primary telemetry
  gx.fillStyle = '#0f172a'; gx.font = `700 86px ${FONT.display}`;
  gx.fillText(line1, 320, 405);
  gx.fillStyle = '#475569'; gx.font = `700 44px ${FONT.mono}`;
  gx.fillText(line2, 320, 495);
  // Crisp horizontal divider
  gx.fillStyle = '#cbd5e1'; gx.fillRect(64, 560, 512, 4);
  // Crimson rounded-style status pill
  gx.fillStyle = '#b91c1c'; gx.fillRect(64, 616, 512, 112);
  gx.fillStyle = '#ffffff'; gx.font = `700 38px ${FONT.mono}`;
  gx.fillText(badge, 320, 674);

  const scr = new Node(UP, [1, 1, 1, 1]);
  scr.tex = scCv; scr.mode = 1; scr.mat = [0.16, 0.0, 0.24]; scr.shadow = false;
  scr.rot = quat.euler(-Math.PI / 2, 0, 0);
  scr.scale = [0.148, 0.194, 1];
  scr.pos = [0, 0.0038, 0];
  deck.add(scr);
  g.add(deck);
  return g;
}

// Realistic studio reference monitor / tabletop console display:
// Flat 2-triangle UP glass pane (zero side faces, zero bevel UV smear) recessed inside a 4-rail anodized aluminum bezel + back chassis.
export function displayMonitor(w, h, tex, { flat = false, stand = false, emissive = 0.35, bezel = 0.016, depth = 0.022 } = {}) {
  const root = Object.assign(new Node(), { _atomic: 'screen' });
  const holder = new Node();
  if (flat) {
    holder.rot = quat.euler(-Math.PI / 2, 0, 0);
    holder.pos = [0, depth * 0.5, 0];
  }
  root.add(holder);

  const shellCol = [0.09, 0.11, 0.13, 1];     // matte anodized dark aluminum
  const trimCol  = [0.24, 0.27, 0.31, 1];     // machined brushed aluminum edge trim
  const chinCol  = [0.12, 0.14, 0.17, 1];     // lower chin bar
  const b = bezel, d = depth, lip = 0.004;

  // Solid back chassis behind the glass
  const back = box(w + b * 2, h + b * 2, d - lip, shellCol, 0, 0, -(d - lip) * 0.5 - 0.001);
  back.mat = [0.32, 0.72, 0];
  // Outer machined metallic perimeter trim (slightly inset in Z for crisp specular edge)
  const trimT = box(w + b * 2 + 0.004, 0.004, d * 0.75, trimCol, 0,  h * 0.5 + b + 0.001, -d * 0.42); trimT.mat = [0.22, 0.85, 0];
  const trimB = box(w + b * 2 + 0.004, 0.004, d * 0.75, trimCol, 0, -h * 0.5 - b - 0.001, -d * 0.42); trimB.mat = [0.22, 0.85, 0];
  const trimL = box(0.004, h + b * 2 + 0.004, d * 0.75, trimCol, -w * 0.5 - b - 0.001, 0, -d * 0.42); trimL.mat = [0.22, 0.85, 0];
  const trimR = box(0.004, h + b * 2 + 0.004, d * 0.75, trimCol,  w * 0.5 + b + 0.001, 0, -d * 0.42); trimR.mat = [0.22, 0.85, 0];

  // 4 raised bezel rails physically framing the recessed flat glass screen
  const railT = box(w + b * 2, b, lip + 0.003, shellCol, 0,  h * 0.5 + b * 0.5, lip * 0.5 - 0.001); railT.mat = [0.26, 0.65, 0];
  const railB = box(w + b * 2, b * 1.25, lip + 0.003, chinCol, 0, -h * 0.5 - b * 0.625, lip * 0.5 - 0.001); railB.mat = [0.28, 0.65, 0];
  const railL = box(b, h, lip + 0.003, shellCol, -w * 0.5 - b * 0.5, 0, lip * 0.5 - 0.001); railL.mat = [0.26, 0.65, 0];
  const railR = box(b, h, lip + 0.003, shellCol,  w * 0.5 + b * 0.5, 0, lip * 0.5 - 0.001); railR.mat = [0.26, 0.65, 0];

  // Subtle status LED on bottom-right chin
  const led = box(0.008, 0.003, 0.002, [0.43, 0.91, 0.85, 1], w * 0.5 - 0.018, -h * 0.5 - b * 0.62, lip + 0.001);
  led.mat = [0.2, 0, 1.4]; led.shadow = false;

  // Flat 2-triangle UP screen quad (zero side faces, zero chamfer UV distortion)
  const scr = new Node(UP, [1, 1, 1, 1]);
  scr.tex = tex; scr.mode = 1; scr.mat = [0.14, 0.04, emissive]; scr.shadow = false;
  scr.scale = [w, h, 1]; scr.pos = [0, 0, 0.0005];

  holder.add(back, trimT, trimB, trimL, trimR, railT, railB, railL, railR, led, scr);

  if (stand && !flat) {
    const neck = box(0.065, 0.042, 0.018, trimCol, 0, -h * 0.5 - b * 1.25 - 0.018, -0.010); neck.mat = [0.24, 0.82, 0];
    const foot = box(Math.min(0.46, w * 0.52), 0.012, 0.095, trimCol, 0, -h * 0.5 - b * 1.25 - 0.042, -0.002); foot.mat = [0.24, 0.82, 0];
    holder.add(neck, foot);
  }
  return root;
}
